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


if __name__ == "__main__":
    run_tests()
