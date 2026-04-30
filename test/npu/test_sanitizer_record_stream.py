# Owner(s): ["module: npu"]
"""
Tests for NPU Sanitizer record_stream detection.

record_stream detection is separate from data race detection:
  - Data race: detected at kernel launch time (raises CUDASanitizerErrors)
  - Missing record_stream: detected at deallocation or via flush_record_stream_warnings()

Per PyTorch docs (torch.Tensor.record_stream), record_stream is NOT needed when
creation_stream has synced with usage_stream before tensor deallocation:
  - creation_stream.wait_stream(usage_stream)
  - creation_stream.wait_event(event recorded on usage_stream)
  - torch_npu.npu.synchronize() (device-level sync covers all directions)

Conversely, usage_stream.wait_stream(creation_stream) only resolves data races
but does NOT guarantee memory safety — record_stream is still needed.

Test matrix:
┌───────────────────────────────────┬──────────────┬───────────────────────┐
│ Scenario                          │ Data race?   │ record_stream needed? │
├───────────────────────────────────┼──────────────┼───────────────────────┤
│ No sync at all                    │ Yes          │ Yes                   │
│ usage.wait(creation) only         │ No           │ Yes                   │
│ creation.wait(usage) only         │ Possible     │ No                    │
│ Both directions synced            │ No           │ No                    │
│ device synchronize                │ No           │ No                    │
│ record_stream called              │ Unresolved   │ No (recorded)         │
│ Same stream                       │ No           │ No                    │
└───────────────────────────────────┴──────────────┴───────────────────────┘
"""

import os

import torch
import torch.cuda._sanitizer as csan
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests


def setup_sanitizer():
    """Enable sanitizer with record_stream checking."""
    os.environ['TORCH_NPU_SANITIZER'] = '1'
    os.environ['TORCH_NPU_SANITIZER_CHECK_RECORD_STREAM'] = '1'
    import torch_npu.npu._sanitizer as sanitizer
    sanitizer.npu_sanitizer.check_record_stream = True
    if not sanitizer.npu_sanitizer.enabled:
        sanitizer.npu_sanitizer.enable()


def reset_sanitizer():
    """Reset sanitizer state between tests."""
    import torch_npu.npu._sanitizer as sanitizer
    if sanitizer.npu_sanitizer.dispatch is not None:
        try:
            sanitizer.npu_sanitizer.dispatch.__exit__(None, None, None)
        except Exception:
            pass
        sanitizer.npu_sanitizer.dispatch = None
    sanitizer.npu_sanitizer.event_handler = None
    sanitizer.npu_sanitizer.enabled = False


def get_event_handler():
    import torch_npu.npu._sanitizer as sanitizer
    return sanitizer.npu_sanitizer.event_handler


class TestDataRaceDetection(TestCase):
    """Data race detection at kernel launch time (unchanged from original sanitizer)."""

    def setUp(self):
        reset_sanitizer()
        setup_sanitizer()

    def tearDown(self):
        reset_sanitizer()

    def test_write_read_race(self):
        """Default stream writes x, stream1 reads x without sync → data race."""
        x = torch.randn(100, device='npu')
        stream1 = torch_npu.npu.Stream()

        with self.assertRaises(csan.CUDASanitizerErrors):
            with torch_npu.npu.stream(stream1):
                _ = x + 1

    def test_write_write_race(self):
        """stream1 writes x, stream2 writes x without mutual sync → data race."""
        x = torch.randn(100, device='npu')
        stream1 = torch_npu.npu.Stream()
        stream2 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            x.add_(1)

        with self.assertRaises(csan.CUDASanitizerErrors):
            with torch_npu.npu.stream(stream2):
                x.mul_(2)

    def test_read_write_race(self):
        """stream1 reads x, stream2 writes x without sync → data race."""
        x = torch.randn(100, device='npu')
        stream1 = torch_npu.npu.Stream()
        stream2 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = x + 1

        with self.assertRaises(csan.CUDASanitizerErrors):
            with torch_npu.npu.stream(stream2):
                x.copy_(torch.zeros_like(x))

    def test_record_stream_does_not_fix_data_race(self):
        """record_stream addresses memory safety, not data races."""
        x = torch.randn(100, device='npu')
        stream1 = torch_npu.npu.Stream()
        x.record_stream(stream1)

        with self.assertRaises(csan.CUDASanitizerErrors):
            with torch_npu.npu.stream(stream1):
                _ = x + 1


class TestMissingRecordStream(TestCase):
    """Missing record_stream detection via flush_record_stream_warnings.

    These tests resolve data races with usage.wait(creation) so that only
    the record_stream check is exercised (no CUDASanitizerErrors raised).
    """

    def setUp(self):
        reset_sanitizer()
        setup_sanitizer()

    def tearDown(self):
        reset_sanitizer()

    def test_cross_stream_no_record_stream(self):
        """Cross-stream use without record_stream or creation→usage sync → warning."""
        x = torch.randn(100, device='npu')
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = x + 1

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertGreater(len(warnings), 0,
            "Should warn: cross-stream use without record_stream or creation→usage sync")

    def test_usage_waits_creation_still_needs_record_stream(self):
        """usage.wait(creation) resolves data race but NOT memory safety → warning."""
        x = torch.randn(100, device='npu')
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = x + 1

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertGreater(len(warnings), 0,
            "usage.wait(creation) does not replace record_stream for memory safety")

    def test_multiple_streams_need_record_stream(self):
        """Tensor used on multiple non-creation streams without record_stream."""
        x = torch.randn(100, device='npu')
        stream1 = torch_npu.npu.Stream()
        stream2 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = x + 1

        stream2.wait_stream(default_stream)
        with torch_npu.npu.stream(stream2):
            _ = x + 2

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertGreaterEqual(len(warnings), 2,
            "Should warn for each non-creation stream that lacks record_stream")

    def test_matmul_cross_stream_no_record_stream(self):
        """matmul on non-creation stream without record_stream → warning."""
        a = torch.empty((128, 128), device="npu")
        b = torch.empty((128, 128), device="npu")
        c = torch.empty((128, 128), device="npu")

        stream0 = torch_npu.npu.Stream()
        event = torch_npu.npu.Event()
        event.record()

        with torch_npu.npu.stream(stream0):
            stream0.wait_event(event)
            torch.matmul(a, b, out=c)

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertGreater(len(warnings), 0,
            "Cross-stream matmul without record_stream should warn")

    def test_producer_consumer_no_record_stream(self):
        """Producer-consumer pattern without record_stream → warning."""
        buf = torch.randn(1000, device='npu')
        producer = torch_npu.npu.Stream()
        consumer = torch_npu.npu.Stream()

        torch_npu.npu.synchronize()

        with torch_npu.npu.stream(producer):
            buf.copy_(torch.ones_like(buf))
            evt = torch_npu.npu.Event()
            evt.record(producer)

        with torch_npu.npu.stream(consumer):
            consumer.wait_event(evt)
            _ = buf.sum()

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertGreater(len(warnings), 0,
            "Producer-consumer without record_stream should warn")


class TestRecordStreamNotNeeded(TestCase):
    """Cases where record_stream is NOT needed (no warnings expected).

    Per PyTorch docs, record_stream is unnecessary when creation_stream has
    synced with usage_stream via wait_stream, wait_event, or device synchronize.
    """

    def setUp(self):
        reset_sanitizer()
        setup_sanitizer()

    def tearDown(self):
        reset_sanitizer()

    def test_same_stream(self):
        """Same-stream operations never need record_stream."""
        x = torch.randn(100, device='npu')
        x.add_(1)
        _ = x + 1

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0)

    def test_device_sync(self):
        """Device synchronize syncs all streams bidirectionally."""
        x = torch.randn(100, device='npu')
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = x + 1

        torch_npu.npu.synchronize()

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0,
            "Device sync covers all streams, no record_stream needed")

    def test_creation_waits_usage_via_wait_stream(self):
        """creation_stream.wait_stream(usage_stream) ensures memory safety."""
        x = torch.randn(100, device='npu')
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = x + 1

        default_stream.wait_stream(stream1)

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0,
            "creation.wait(usage) ensures memory safety")

    def test_creation_waits_usage_via_event(self):
        """creation_stream.wait_event(event_on_usage) ensures memory safety."""
        x = torch.randn(100, device='npu')
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = x + 1
            event = torch_npu.npu.Event()
            event.record(stream1)

        default_stream.wait_event(event)

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0,
            "creation.wait_event(event_on_usage) ensures memory safety")

    def test_record_stream_suppresses_warning(self):
        """Calling record_stream suppresses the warning for that stream."""
        x = torch.randn(100, device='npu')
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        x.record_stream(stream1)
        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = x + 1

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0,
            "record_stream should suppress the warning")

    def test_multiple_streams_with_device_sync_between(self):
        """Multiple cross-stream uses with device sync between each."""
        x = torch.randn(100, device='npu')
        stream1 = torch_npu.npu.Stream()
        stream2 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = x + 1
        torch_npu.npu.synchronize()

        stream2.wait_stream(default_stream)
        with torch_npu.npu.stream(stream2):
            _ = x + 2
        torch_npu.npu.synchronize()

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0,
            "Device sync between uses covers record_stream")

    def test_matmul_with_event_sync_and_device_sync(self):
        """matmul with event sync for data race + device sync for memory safety."""
        a = torch.empty((128, 128), device="npu")
        b = torch.empty((128, 128), device="npu")
        c = torch.empty((128, 128), device="npu")

        stream0 = torch_npu.npu.Stream()
        event = torch_npu.npu.Event()
        event.record()

        with torch_npu.npu.stream(stream0):
            stream0.wait_event(event)
            torch.matmul(a, b, out=c)

        torch_npu.npu.synchronize()

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0)


class TestCorrectUsage(TestCase):
    """Fully correct usage: no data race AND no record_stream warning."""

    def setUp(self):
        reset_sanitizer()
        setup_sanitizer()

    def tearDown(self):
        reset_sanitizer()

    def test_full_correct_pattern(self):
        """sync (data race) + record_stream (memory safety): no issues."""
        x = torch.randn(100, device='npu')
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        x.record_stream(stream1)
        stream1.wait_stream(default_stream)

        with torch_npu.npu.stream(stream1):
            _ = x + 1

        torch_npu.npu.synchronize()

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0)

    def test_producer_consumer_correct(self):
        """Producer-consumer with proper sync and record_stream."""
        buf = torch.randn(1000, device='npu')
        prod = torch_npu.npu.Stream()
        cons = torch_npu.npu.Stream()

        torch_npu.npu.synchronize()
        buf.record_stream(prod)
        buf.record_stream(cons)

        with torch_npu.npu.stream(prod):
            buf.copy_(torch.ones_like(buf))
            evt = torch_npu.npu.Event()
            evt.record(prod)

        with torch_npu.npu.stream(cons):
            cons.wait_event(evt)
            _ = buf.sum()

        torch_npu.npu.synchronize()

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0)

    def test_creation_waits_usage_no_record_stream(self):
        """Per PyTorch docs: creation.wait(usage) before deallocation is sufficient."""
        x = torch.randn(100, device='npu')
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = x + 1

        default_stream.wait_stream(stream1)

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0)

    def test_complex_multi_stream(self):
        """Complex scenario: multiple tensors, multiple streams, all correct."""
        a = torch.randn(50, device='npu')
        b = torch.randn(50, device='npu')
        c = torch.randn(50, device='npu')
        stream1 = torch_npu.npu.Stream()
        stream2 = torch_npu.npu.Stream()

        torch_npu.npu.synchronize()
        a.record_stream(stream1)
        b.record_stream(stream1)
        b.record_stream(stream2)
        c.record_stream(stream2)

        with torch_npu.npu.stream(stream1):
            _ = a + b
        torch_npu.npu.synchronize()

        with torch_npu.npu.stream(stream2):
            _ = b + c
        torch_npu.npu.synchronize()

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0)


class TestEdgeCases(TestCase):
    """Edge cases and boundary conditions."""

    def setUp(self):
        reset_sanitizer()
        setup_sanitizer()

    def tearDown(self):
        reset_sanitizer()

    def test_empty_stream_usage(self):
        """No operations on a stream → no warnings."""
        stream = torch_npu.npu.Stream()
        with torch_npu.npu.stream(stream):
            pass
        torch_npu.npu.synchronize()

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0)

    def test_record_stream_before_cross_stream_use(self):
        """record_stream called before cross-stream use."""
        x = torch.randn(100, device='npu')
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        x.record_stream(stream1)
        stream1.wait_stream(default_stream)

        with torch_npu.npu.stream(stream1):
            _ = x + 1

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0)

    def test_tensor_reuse_after_deallocation(self):
        """Tensor deallocation and memory reuse."""
        x = torch.randn(100, device='npu')
        del x

        y = torch.randn(100, device='npu')
        stream = torch_npu.npu.Stream()

        torch_npu.npu.synchronize()
        y.record_stream(stream)

        stream.wait_stream(torch_npu.npu.default_stream())
        with torch_npu.npu.stream(stream):
            _ = y + 1

        torch_npu.npu.synchronize()

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0)

    def test_record_stream_partial_coverage(self):
        """record_stream for one stream but not another."""
        x = torch.randn(100, device='npu')
        stream1 = torch_npu.npu.Stream()
        stream2 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        x.record_stream(stream1)

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = x + 1

        stream2.wait_stream(default_stream)
        with torch_npu.npu.stream(stream2):
            _ = x + 2

        warnings = get_event_handler().flush_record_stream_warnings()
        stream1_warnings = [w for w in warnings if w.usage_stream == int(stream1.npu_stream)]
        stream2_warnings = [w for w in warnings if w.usage_stream == int(stream2.npu_stream)]
        self.assertEqual(len(stream1_warnings), 0, "stream1 has record_stream, no warning")
        self.assertGreater(len(stream2_warnings), 0, "stream2 lacks record_stream, should warn")


class TestSanitizerDisabled(TestCase):
    """Behavior when sanitizer is disabled."""

    def setUp(self):
        reset_sanitizer()
        os.environ.pop('TORCH_NPU_SANITIZER', None)
        os.environ.pop('TORCH_NPU_SANITIZER_CHECK_RECORD_STREAM', None)

    def test_no_errors_when_disabled(self):
        """No sanitizer errors when disabled, even with cross-stream usage."""
        x = torch.randn(100, device='npu')
        stream = torch_npu.npu.Stream()
        error_raised = False
        try:
            with torch_npu.npu.stream(stream):
                _ = x + 1
            torch_npu.npu.synchronize()
        except Exception:
            error_raised = True

        self.assertFalse(error_raised,
            "Sanitizer disabled: no errors should be raised")


class TestViewAndSlice(TestCase):
    """View / slice tracking — verifies storage-level data_ptr semantics.

    The C++ trace at NpuCachingAllocator::recordStream uses storage.data_ptr().get()
    (storage start). For tracking to be consistent, the Python kernel-launch path
    must also key on storage start, not on tensor.data_ptr() (which includes
    storage_offset for views). These tests guard that consistency.
    """

    def setUp(self):
        reset_sanitizer()
        setup_sanitizer()

    def tearDown(self):
        reset_sanitizer()

    def test_view_cross_stream_no_record_stream_warns(self):
        """Cross-stream use of a sliced VIEW without record_stream must warn.

        Bug being guarded: previously NPUArgumentHandler used view.data_ptr()
        (storage_start + offset), which never matched the storage_start key
        in _npu_tensors → silent false negative.
        """
        x = torch.randn(100, device='npu')
        view = x[10:50]
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = view + 1

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertGreater(len(warnings), 0,
            "Cross-stream use of a view shares the underlying storage and "
            "must be tracked back to it")

    def test_full_record_stream_covers_view_use(self):
        """record_stream on full tensor should suppress warning for view use."""
        x = torch.randn(100, device='npu')
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        x.record_stream(stream1)
        view = x[10:50]

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = view + 1

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0,
            "record_stream on full tensor covers any view of the same storage")

    def test_view_record_stream_covers_full_use(self):
        """record_stream on a view should suppress warning for the full tensor use.

        view.record_stream(stream) → C++ chokepoint sees storage start (same as
        full tensor), so it must apply to the entire storage.
        """
        x = torch.randn(100, device='npu')
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        view = x[10:50]
        view.record_stream(stream1)

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = x + 1

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0,
            "record_stream on a view records against the shared storage")

    def test_transpose_view_tracking(self):
        """Transposed (non-contiguous) view shares storage with original."""
        x = torch.randn((10, 20), device='npu')
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        x.record_stream(stream1)
        view = x.transpose(0, 1)

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = view + 1

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0)

    def test_strided_slice_tracking(self):
        """Strided slice (x[::2]) shares storage with x."""
        x = torch.randn(200, device='npu')
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        x.record_stream(stream1)
        view = x[::2]

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = view + 1

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0)

    def test_unrelated_storages_not_cross_pollinated(self):
        """Independent allocations must not share record_stream state."""
        x = torch.randn(100, device='npu')
        y = torch.randn(100, device='npu')
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        x.record_stream(stream1)  # only x

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = y + 1

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertGreater(len(warnings), 0,
            "y has no record_stream, must warn")
        x_storage = x.untyped_storage().data_ptr()
        x_warnings = [w for w in warnings if w.data_ptr == x_storage]
        self.assertEqual(len(x_warnings), 0,
            "x has record_stream and was not used cross-stream")


class TestMemoryReuse(TestCase):
    """Memory address reuse must not inherit stale record_stream state."""

    def setUp(self):
        reset_sanitizer()
        setup_sanitizer()

    def tearDown(self):
        reset_sanitizer()

    def test_no_stale_recorded_streams_after_realloc(self):
        """Free a recorded tensor; new alloc at same address must not inherit recorded_streams."""
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        x = torch.randn(100, device='npu')
        x.record_stream(stream1)
        del x

        y = torch.randn(100, device='npu')

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = y + 1

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertGreater(len(warnings), 0,
            "y must not inherit x's record_stream state even at the same address")

    def test_realloc_with_explicit_record_stream(self):
        """Free, realloc, record_stream on new tensor → no warning."""
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        x = torch.randn(100, device='npu')
        del x

        y = torch.randn(100, device='npu')
        y.record_stream(stream1)

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = y + 1

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0)


class TestRecordStreamTiming(TestCase):
    """When record_stream is called relative to cross-stream use."""

    def setUp(self):
        reset_sanitizer()
        setup_sanitizer()

    def tearDown(self):
        reset_sanitizer()

    def test_record_stream_after_cross_use_before_dealloc(self):
        """Per docs: record_stream order vs cross-stream use does NOT matter,
        only record_stream-before-deallocation matters."""
        x = torch.randn(100, device='npu')
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = x + 1

        x.record_stream(stream1)  # AFTER the cross-stream use

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0,
            "record_stream after use but before dealloc must suppress")

    def test_idempotent_record_stream(self):
        """Calling record_stream multiple times with the same stream is idempotent."""
        x = torch.randn(100, device='npu')
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        x.record_stream(stream1)
        x.record_stream(stream1)
        x.record_stream(stream1)

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = x + 1

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0)

    def test_record_stream_for_multiple_streams(self):
        """record_stream covers each stream that was registered."""
        x = torch.randn(100, device='npu')
        s1 = torch_npu.npu.Stream()
        s2 = torch_npu.npu.Stream()
        s3 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        x.record_stream(s1)
        x.record_stream(s2)
        x.record_stream(s3)

        for s in [s1, s2, s3]:
            s.wait_stream(default_stream)
            with torch_npu.npu.stream(s):
                _ = x + 1

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0)


class TestRecordStreamSequenceBoundaries(TestCase):
    """Sequence-sensitive coverage for deferred record_stream checks."""

    def setUp(self):
        reset_sanitizer()
        setup_sanitizer()

    def tearDown(self):
        reset_sanitizer()

    def test_creation_waits_usage_only_covers_prior_uses(self):
        """Midway creation.wait(usage) must not cover later cross-stream uses."""
        x = torch.randn(100, device='npu')
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = x + 1

        default_stream.wait_stream(stream1)

        with torch_npu.npu.stream(stream1):
            _ = x + 2

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertGreater(len(warnings), 0,
            "creation.wait(usage) in the middle only covers prior uses, not later ones")

    def test_creation_waits_usage_after_last_use_covers_all_uses(self):
        """A final creation.wait(usage) must cover multiple prior uses on one stream."""
        x = torch.randn(100, device='npu')
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = x + 1
            _ = x + 2

        default_stream.wait_stream(stream1)

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0,
            "A final creation.wait(usage) should cover all earlier uses on that stream")

    def test_non_default_allocation_stream_without_record_stream_warns(self):
        """Tensor allocated on a non-default stream still needs record_stream or reverse sync."""
        usage_stream = torch_npu.npu.Stream()
        allocation_stream = torch_npu.npu.Stream()

        with torch_npu.npu.stream(allocation_stream):
            x = torch.randn(100, device='npu')

        usage_stream.wait_stream(allocation_stream)
        with torch_npu.npu.stream(usage_stream):
            _ = x + 1

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertGreater(len(warnings), 0,
            "usage.wait(allocation) resolves data race only; memory safety still needs reverse sync "
            "or record_stream even for non-default allocation streams")

    def test_non_default_allocation_stream_with_reverse_sync_no_warning(self):
        """Reverse sync from allocation stream covers non-default allocation streams."""
        usage_stream = torch_npu.npu.Stream()
        allocation_stream = torch_npu.npu.Stream()

        with torch_npu.npu.stream(allocation_stream):
            x = torch.randn(100, device='npu')

        usage_stream.wait_stream(allocation_stream)
        with torch_npu.npu.stream(usage_stream):
            _ = x + 1

        allocation_stream.wait_stream(usage_stream)

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0,
            "allocation_stream.wait_stream(usage_stream) should replace record_stream")

    def test_creation_wait_event_only_covers_prior_uses(self):
        """Midway creation.wait_event(event_on_usage) must not cover later uses."""
        x = torch.randn(100, device='npu')
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = x + 1
            event = torch_npu.npu.Event()
            event.record(stream1)

        default_stream.wait_event(event)

        with torch_npu.npu.stream(stream1):
            _ = x + 2

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertGreater(len(warnings), 0,
            "wait_event in the middle only covers work before that event")

    def test_creation_wait_event_after_last_use_covers_all_uses(self):
        """A final event on the usage stream covers all earlier uses."""
        x = torch.randn(100, device='npu')
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = x + 1
            _ = x + 2
            event = torch_npu.npu.Event()
            event.record(stream1)

        default_stream.wait_event(event)

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0,
            "A final event sync should cover all earlier uses on that stream")


class TestCpuNpuHeterogeneousRecordStream(TestCase):
    """CPU-NPU heterogeneous copies should track only the NPU storage side."""

    def setUp(self):
        reset_sanitizer()
        setup_sanitizer()

    def tearDown(self):
        reset_sanitizer()

    def test_cpu_to_npu_copy_cross_stream_warns_for_npu_destination(self):
        """CPU source is ignored, but NPU destination still needs lifetime safety."""
        cpu_src = torch.randn(100)
        npu_dst = torch.empty(100, device='npu')
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            npu_dst.copy_(cpu_src, non_blocking=True)

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertGreater(len(warnings), 0,
            "CPU->NPU copy writes NPU storage on a non-allocation stream")

    def test_cpu_to_npu_copy_with_record_stream_no_warning(self):
        """record_stream should cover the NPU destination in CPU->NPU copies."""
        cpu_src = torch.randn(100)
        npu_dst = torch.empty(100, device='npu')
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        npu_dst.record_stream(stream1)
        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            npu_dst.copy_(cpu_src, non_blocking=True)

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0)

    def test_npu_to_cpu_copy_cross_stream_warns_for_npu_source(self):
        """CPU destination is ignored, but NPU source is read on another stream."""
        npu_src = torch.randn(100, device='npu')
        cpu_dst = torch.empty(100)
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            cpu_dst.copy_(npu_src, non_blocking=True)

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertGreater(len(warnings), 0,
            "NPU->CPU copy reads NPU storage on a non-allocation stream")

    def test_npu_to_cpu_copy_with_reverse_sync_no_warning(self):
        """Reverse sync should cover NPU source lifetime in NPU->CPU copies."""
        npu_src = torch.randn(100, device='npu')
        cpu_dst = torch.empty(100)
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            cpu_dst.copy_(npu_src, non_blocking=True)

        default_stream.wait_stream(stream1)

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0)

    def test_cpu_only_work_inside_npu_stream_is_ignored(self):
        """CPU-only tensors should not be tracked by record_stream detection."""
        cpu_x = torch.randn(100)
        stream1 = torch_npu.npu.Stream()

        with torch_npu.npu.stream(stream1):
            _ = cpu_x + 1

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0)


class TestHeterogeneousPipelineRecordStream(TestCase):
    """Pipeline-like model stream plus data stream with NPU-CPU-NPU transfers."""

    def setUp(self):
        reset_sanitizer()
        setup_sanitizer()

    def tearDown(self):
        reset_sanitizer()

    def test_model_stream_output_to_cpu_to_npu_on_data_stream_warns(self):
        """Reading model output on data stream needs record_stream or reverse sync."""
        model_input = torch.randn(32, 32, device='npu')
        model_weight = torch.randn(32, 32, device='npu')
        cpu_stage = torch.empty(32, 32)
        data_stream = torch_npu.npu.Stream()
        model_stream = torch_npu.npu.default_stream()

        model_output = torch.matmul(model_input, model_weight).relu()
        ready = torch_npu.npu.Event()
        ready.record(model_stream)

        with torch_npu.npu.stream(data_stream):
            data_stream.wait_event(ready)
            cpu_stage.copy_(model_output, non_blocking=True)
            cpu_stage = cpu_stage + 1
            npu_stage = cpu_stage.to('npu', non_blocking=True)
            _ = npu_stage * 2

        warnings = get_event_handler().flush_record_stream_warnings()
        model_output_storage = model_output.untyped_storage().data_ptr()
        model_output_warnings = [w for w in warnings if w.data_ptr == model_output_storage]
        self.assertGreater(len(model_output_warnings), 0,
            "NPU->CPU copy on data stream reads model_output cross-stream and should warn "
            "without record_stream or model_stream.wait_stream(data_stream)")

    def test_model_stream_output_to_cpu_to_npu_with_record_stream_no_warning(self):
        """record_stream covers the model output while data stream performs NPU->CPU."""
        model_input = torch.randn(32, 32, device='npu')
        model_weight = torch.randn(32, 32, device='npu')
        cpu_stage = torch.empty(32, 32)
        data_stream = torch_npu.npu.Stream()
        model_stream = torch_npu.npu.default_stream()

        model_output = torch.matmul(model_input, model_weight).relu()
        model_output.record_stream(data_stream)
        ready = torch_npu.npu.Event()
        ready.record(model_stream)

        with torch_npu.npu.stream(data_stream):
            data_stream.wait_event(ready)
            cpu_stage.copy_(model_output, non_blocking=True)
            cpu_stage = cpu_stage + 1
            npu_stage = cpu_stage.to('npu', non_blocking=True)
            _ = npu_stage * 2

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0)


class TestHeterogeneousPipelineEdgeCases(TestCase):
    """Additional CPU-NPU pipeline edge cases."""

    def setUp(self):
        reset_sanitizer()
        setup_sanitizer()

    def tearDown(self):
        reset_sanitizer()

    def test_tensor_to_cpu_cross_stream_warns_for_npu_source(self):
        """Tensor.to('cpu') should be modeled as a D2H read of the NPU storage."""
        model_input = torch.randn(32, 32, device='npu')
        model_weight = torch.randn(32, 32, device='npu')
        data_stream = torch_npu.npu.Stream()
        model_stream = torch_npu.npu.default_stream()

        model_output = torch.matmul(model_input, model_weight).relu()
        ready = torch_npu.npu.Event()
        ready.record(model_stream)

        with torch_npu.npu.stream(data_stream):
            data_stream.wait_event(ready)
            cpu_stage = model_output.to('cpu', non_blocking=True)
            cpu_stage = cpu_stage + 1
            _ = cpu_stage.to('npu', non_blocking=True)

        warnings = get_event_handler().flush_record_stream_warnings()
        model_output_storage = model_output.untyped_storage().data_ptr()
        d2h_warnings = [
            w for w in warnings if w.data_ptr == model_output_storage
        ]

        self.assertGreater(
            len(d2h_warnings), 0,
            "Tensor.to('cpu') reads the NPU source storage on data_stream and should warn "
            "without record_stream or model_stream.wait_stream(data_stream)"
        )

    def test_tensor_to_cpu_with_record_stream_no_warning(self):
        """record_stream should cover Tensor.to('cpu') D2H reads."""
        model_input = torch.randn(32, 32, device='npu')
        model_weight = torch.randn(32, 32, device='npu')
        data_stream = torch_npu.npu.Stream()
        model_stream = torch_npu.npu.default_stream()

        model_output = torch.matmul(model_input, model_weight).relu()
        model_output.record_stream(data_stream)
        ready = torch_npu.npu.Event()
        ready.record(model_stream)

        with torch_npu.npu.stream(data_stream):
            data_stream.wait_event(ready)
            cpu_stage = model_output.to('cpu', non_blocking=True)
            cpu_stage = cpu_stage + 1
            _ = cpu_stage.to('npu', non_blocking=True)

        warnings = get_event_handler().flush_record_stream_warnings()
        model_output_storage = model_output.untyped_storage().data_ptr()
        model_output_warnings = [
            w for w in warnings if w.data_ptr == model_output_storage
        ]

        self.assertEqual(
            len(model_output_warnings), 0,
            "record_stream should cover Tensor.to('cpu') D2H reads of model_output"
        )

    def test_blocking_tensor_to_cpu_after_wait_event_no_warning(self):
        """Blocking Tensor.to('cpu') completion should be modeled as a stream sync."""
        model_input = torch.randn(32, 32, device='npu')
        model_weight = torch.randn(32, 32, device='npu')
        data_stream = torch_npu.npu.Stream()
        model_stream = torch_npu.npu.default_stream()

        model_output = torch.matmul(model_input, model_weight).relu()
        ready = torch_npu.npu.Event()
        ready.record(model_stream)

        with torch_npu.npu.stream(data_stream):
            data_stream.wait_event(ready)
            _ = model_output.to('cpu', non_blocking=False)

        warnings = get_event_handler().flush_record_stream_warnings()
        model_output_storage = model_output.untyped_storage().data_ptr()
        model_output_warnings = [
            w for w in warnings if w.data_ptr == model_output_storage
        ]

        self.assertEqual(
            len(model_output_warnings), 0,
            "blocking Tensor.to('cpu') should complete the D2H usage before returning, "
            "so it should not leave a deferred record_stream warning"
        )

    def test_model_output_to_cpu_without_wait_event_raises_data_race(self):
        """Data stream must wait for model stream before reading model output."""
        model_input = torch.randn(32, 32, device='npu')
        model_weight = torch.randn(32, 32, device='npu')
        cpu_stage = torch.empty(32, 32)
        data_stream = torch_npu.npu.Stream()

        model_output = torch.matmul(model_input, model_weight).relu()

        with self.assertRaises(csan.CUDASanitizerErrors):
            with torch_npu.npu.stream(data_stream):
                cpu_stage.copy_(model_output, non_blocking=True)

    def test_blocking_npu_to_cpu_copy_after_wait_event_no_warning(self):
        """Blocking D2H copy should not warn after explicit stream wait and sync."""
        model_input = torch.randn(32, 32, device='npu')
        model_weight = torch.randn(32, 32, device='npu')
        cpu_stage = torch.empty(32, 32)
        data_stream = torch_npu.npu.Stream()
        model_stream = torch_npu.npu.default_stream()

        model_output = torch.matmul(model_input, model_weight).relu()
        ready = torch_npu.npu.Event()
        ready.record(model_stream)

        with torch_npu.npu.stream(data_stream):
            data_stream.wait_event(ready)
            cpu_stage.copy_(model_output, non_blocking=False)

        data_stream.synchronize()

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0,
            "explicit data_stream.synchronize() should cover the D2H use before flush")

    def test_non_contiguous_npu_cpu_npu_pipeline_with_record_stream_no_warning(self):
        """Non-contiguous D2H plus H2D path should still be covered by record_stream."""
        model_input = torch.randn(16, 32, device='npu')
        model_weight = torch.randn(32, 16, device='npu')
        cpu_stage = torch.empty(15, 16)
        data_stream = torch_npu.npu.Stream()
        model_stream = torch_npu.npu.default_stream()

        model_output = torch.matmul(model_input, model_weight).relu()
        model_view = model_output.transpose(0, 1)[1:]
        model_output.record_stream(data_stream)
        ready = torch_npu.npu.Event()
        ready.record(model_stream)

        with torch_npu.npu.stream(data_stream):
            data_stream.wait_event(ready)
            cpu_stage.copy_(model_view, non_blocking=True)
            cpu_stage = cpu_stage.to(torch.float16)
            npu_stage = cpu_stage.to('npu', non_blocking=True)
            _ = npu_stage.to(torch.float32) + 1

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0,
            "record_stream on the base tensor should cover non-contiguous view reads "
            "and dtype-converting NPU-CPU-NPU pipeline work")

    def test_non_contiguous_npu_cpu_npu_pipeline_without_record_stream_warns(self):
        """Non-contiguous D2H reads the base NPU storage on the data stream."""
        model_input = torch.randn(16, 32, device='npu')
        model_weight = torch.randn(32, 16, device='npu')
        cpu_stage = torch.empty(15, 16)
        data_stream = torch_npu.npu.Stream()
        model_stream = torch_npu.npu.default_stream()

        model_output = torch.matmul(model_input, model_weight).relu()
        model_view = model_output.transpose(0, 1)[1:]
        ready = torch_npu.npu.Event()
        ready.record(model_stream)

        with torch_npu.npu.stream(data_stream):
            data_stream.wait_event(ready)
            cpu_stage.copy_(model_view, non_blocking=True)
            cpu_stage = cpu_stage.to(torch.float16)
            npu_stage = cpu_stage.to('npu', non_blocking=True)
            _ = npu_stage.to(torch.float32) + 1

        warnings = get_event_handler().flush_record_stream_warnings()
        model_output_storage = model_output.untyped_storage().data_ptr()
        model_output_warnings = [w for w in warnings if w.data_ptr == model_output_storage]
        self.assertGreater(len(model_output_warnings), 0,
            "non-contiguous D2H still reads the original NPU storage on data_stream")


class TestBlockingD2HDataRace(TestCase):
    def setUp(self):
        reset_sanitizer()
        setup_sanitizer()

    def tearDown(self):
        reset_sanitizer()

    def test_blocking_npu_to_cpu_without_wait_event_raises_data_race(self):
        """blocking D2H 也不能替代 stream 依赖；无 wait_event 仍应报 data race。"""
        model_input = torch.randn(32, 32, device='npu')
        model_weight = torch.randn(32, 32, device='npu')
        cpu_stage = torch.empty(32, 32)
        data_stream = torch_npu.npu.Stream()

        model_output = torch.matmul(model_input, model_weight).relu()

        with self.assertRaises(csan.CUDASanitizerErrors):
            with torch_npu.npu.stream(data_stream):
                cpu_stage.copy_(model_output, non_blocking=False)


class TestBlockingD2HSequenceBoundary(TestCase):
    def setUp(self):
        reset_sanitizer()
        setup_sanitizer()

    def tearDown(self):
        reset_sanitizer()

    def test_blocking_copy_sync_only_covers_prior_use_not_later_use(self):
        """blocking D2H 的同步只覆盖该次 copy，不能覆盖后续新的跨流 NPU 使用。"""
        model_input = torch.randn(32, 32, device='npu')
        model_weight = torch.randn(32, 32, device='npu')
        cpu_stage = torch.empty(32, 32)
        data_stream = torch_npu.npu.Stream()
        model_stream = torch_npu.npu.default_stream()

        model_output = torch.matmul(model_input, model_weight).relu()
        ready = torch_npu.npu.Event()
        ready.record(model_stream)

        with torch_npu.npu.stream(data_stream):
            data_stream.wait_event(ready)

            # blocking D2H：这次读 model_output 已经完成，不应产生 warning
            cpu_stage.copy_(model_output, non_blocking=False)

            # 后续又在 data_stream 上异步使用 model_output。
            # 这次使用没有 record_stream，也没有 model_stream.wait_stream(data_stream)，应产生 warning。
            _ = model_output + 1

        with torch_npu.npu.stream(data_stream):
            _ = model_output + 1

        warnings = get_event_handler().flush_record_stream_warnings()
        model_output_storage = model_output.untyped_storage().data_ptr()
        model_output_warnings = [
            w for w in warnings if w.data_ptr == model_output_storage
        ]

        add_warnings = [w for w in model_output_warnings if "add" in w.usage.operator]
        self.assertGreater(
            len(add_warnings), 0,
            "blocking D2H 只能覆盖之前的 copy，不能覆盖后续 data_stream 上新的 NPU 使用"
        )

class TestAsyncD2HStreamSynchronize(TestCase):
    def setUp(self):
        reset_sanitizer()
        setup_sanitizer()

    def tearDown(self):
        reset_sanitizer()

    def test_async_d2h_then_stream_synchronize_no_warning(self):
        """non_blocking=True 的 D2H 后，如果显式同步 data_stream，应无 record_stream warning。"""
        model_input = torch.randn(32, 32, device='npu')
        model_weight = torch.randn(32, 32, device='npu')
        cpu_stage = torch.empty(32, 32)
        data_stream = torch_npu.npu.Stream()
        model_stream = torch_npu.npu.default_stream()

        model_output = torch.matmul(model_input, model_weight).relu()
        ready = torch_npu.npu.Event()
        ready.record(model_stream)

        with torch_npu.npu.stream(data_stream):
            data_stream.wait_event(ready)
            cpu_stage.copy_(model_output, non_blocking=True)

        data_stream.synchronize()

        warnings = get_event_handler().flush_record_stream_warnings()
        model_output_storage = model_output.untyped_storage().data_ptr()
        model_output_warnings = [
            w for w in warnings if w.data_ptr == model_output_storage
        ]

        self.assertEqual(
            len(model_output_warnings), 0,
            "data_stream.synchronize() 后，该 stream 上对 model_output 的异步 D2H 使用已完成，不应 warning"
        )


class TestAsyncD2HStreamSynchronizeBoundary(TestCase):
    def setUp(self):
        reset_sanitizer()
        setup_sanitizer()

    def tearDown(self):
        reset_sanitizer()

    def test_stream_synchronize_only_covers_prior_async_d2h(self):
        """stream.synchronize 只覆盖同步点之前的使用，不覆盖之后的新跨流使用。"""
        model_input = torch.randn(32, 32, device='npu')
        model_weight = torch.randn(32, 32, device='npu')
        cpu_stage = torch.empty(32, 32)
        data_stream = torch_npu.npu.Stream()
        model_stream = torch_npu.npu.default_stream()

        model_output = torch.matmul(model_input, model_weight).relu()
        ready = torch_npu.npu.Event()
        ready.record(model_stream)

        with torch_npu.npu.stream(data_stream):
            data_stream.wait_event(ready)
            cpu_stage.copy_(model_output, non_blocking=True)

        data_stream.synchronize()

        with torch_npu.npu.stream(data_stream):
            _ = model_output + 1

        warnings = get_event_handler().flush_record_stream_warnings()
        model_output_storage = model_output.untyped_storage().data_ptr()
        model_output_warnings = [
            w for w in warnings if w.data_ptr == model_output_storage
        ]

        add_warnings = [w for w in model_output_warnings if "add" in w.usage.operator]
        self.assertGreater(
            len(add_warnings), 0,
            "stream.synchronize 只能覆盖同步点之前的 D2H，不能覆盖之后新的 data_stream 使用"
        )


class TestPinnedCpuH2DRecordStream(TestCase):
    def setUp(self):
        reset_sanitizer()
        setup_sanitizer()

    def tearDown(self):
        reset_sanitizer()

    def _make_pinned_cpu_tensor(self, *shape):
        try:
            return torch.randn(*shape).pin_memory()
        except RuntimeError as e:
            self.skipTest(f"pin_memory is not available in this environment: {e}")

    def test_pinned_cpu_to_npu_cross_stream_warns_for_npu_destination(self):
        """CPU pinned source 不追踪，但 H2D 的 NPU destination 仍应按 NPU storage 检查。"""
        cpu_src = self._make_pinned_cpu_tensor(1024)
        npu_dst = torch.empty(1024, device='npu')

        data_stream = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        data_stream.wait_stream(default_stream)
        with torch_npu.npu.stream(data_stream):
            npu_dst.copy_(cpu_src, non_blocking=True)

        warnings = get_event_handler().flush_record_stream_warnings()
        npu_dst_storage = npu_dst.untyped_storage().data_ptr()
        npu_dst_warnings = [
            w for w in warnings if w.data_ptr == npu_dst_storage
        ]

        self.assertGreater(
            len(npu_dst_warnings), 0,
            "H2D copy writes NPU destination on data_stream; NPU dst should need record_stream or reverse sync"
        )

    def test_pinned_cpu_to_npu_with_record_stream_no_warning(self):
        """record_stream 应覆盖 pinned CPU -> NPU 的 NPU destination。"""
        cpu_src = self._make_pinned_cpu_tensor(1024)
        npu_dst = torch.empty(1024, device='npu')

        data_stream = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        npu_dst.record_stream(data_stream)

        data_stream.wait_stream(default_stream)
        with torch_npu.npu.stream(data_stream):
            npu_dst.copy_(cpu_src, non_blocking=True)

        warnings = get_event_handler().flush_record_stream_warnings()
        npu_dst_storage = npu_dst.untyped_storage().data_ptr()
        npu_dst_warnings = [
            w for w in warnings if w.data_ptr == npu_dst_storage
        ]

        self.assertEqual(len(npu_dst_warnings), 0)


class TestVariousOps(TestCase):
    """Verify the chokepoint trace works across a variety of op types."""

    def setUp(self):
        reset_sanitizer()
        setup_sanitizer()

    def tearDown(self):
        reset_sanitizer()

    def _run_op_cross_stream_with_record(self, fn):
        x = torch.randn(100, device='npu')
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        x.record_stream(stream1)
        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            fn(x)

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0)

    def test_pointwise_relu(self):
        self._run_op_cross_stream_with_record(lambda x: torch.relu(x))

    def test_pointwise_sigmoid(self):
        self._run_op_cross_stream_with_record(lambda x: torch.sigmoid(x))

    def test_inplace_add(self):
        self._run_op_cross_stream_with_record(lambda x: x.add_(1))

    def test_inplace_mul(self):
        self._run_op_cross_stream_with_record(lambda x: x.mul_(2))

    def test_reduction_sum(self):
        self._run_op_cross_stream_with_record(lambda x: x.sum())

    def test_reduction_mean(self):
        self._run_op_cross_stream_with_record(lambda x: x.mean())

    def test_cat(self):
        a = torch.randn(50, device='npu')
        b = torch.randn(50, device='npu')
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        a.record_stream(stream1)
        b.record_stream(stream1)
        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = torch.cat([a, b])

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0)

    def test_stack(self):
        a = torch.randn(50, device='npu')
        b = torch.randn(50, device='npu')
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        a.record_stream(stream1)
        b.record_stream(stream1)
        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = torch.stack([a, b])

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0)


class TestZeroSizedTensor(TestCase):
    """Empty / zero-sized tensors should not crash and should not warn meaninglessly."""

    def setUp(self):
        reset_sanitizer()
        setup_sanitizer()

    def tearDown(self):
        reset_sanitizer()

    def test_empty_tensor_record_stream_no_crash(self):
        x = torch.empty(0, device='npu')
        stream = torch_npu.npu.Stream()
        # Should not crash
        x.record_stream(stream)

    def test_zero_sized_view_no_warn(self):
        x = torch.randn(100, device='npu')
        view = x[10:10]  # zero-size slice but valid storage
        stream = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        x.record_stream(stream)
        stream.wait_stream(default_stream)
        with torch_npu.npu.stream(stream):
            _ = view + 1

        warnings = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(warnings), 0)


class TestFlushBehavior(TestCase):
    """flush_record_stream_warnings semantics."""

    def setUp(self):
        reset_sanitizer()
        setup_sanitizer()

    def tearDown(self):
        reset_sanitizer()

    def test_flush_consistent_without_state_change(self):
        """Two consecutive flushes return the same number of warnings."""
        x = torch.randn(100, device='npu')
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = x + 1

        first = get_event_handler().flush_record_stream_warnings()
        second = get_event_handler().flush_record_stream_warnings()
        self.assertEqual(len(first), len(second))

    def test_dealloc_records_into_error_log(self):
        """Tensors freed before flush still record their warnings into record_stream_errors."""
        import gc
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()

        x = torch.randn(100, device='npu')
        stream1.wait_stream(default_stream)
        with torch_npu.npu.stream(stream1):
            _ = x + 1
        del x
        gc.collect()

        self.assertGreater(len(get_event_handler().record_stream_errors), 0,
            "dealloc-time warnings should accumulate in record_stream_errors")


if __name__ == "__main__":
    run_tests()
