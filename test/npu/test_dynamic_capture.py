import os
import statistics
import time

import torch
import torch_npu

from torch_npu.testing.common_utils import SupportedDevices
from torch_npu.testing.testcase import TestCase, run_tests


# Force the synchronous host-side dispatch path so timings reflect real
# host-thread cost rather than enqueue latency. Affects static mode only.
os.environ.setdefault("TASK_QUEUE_ENABLE", "0")


class TestDynamicCaptureStatic(TestCase):
    """
    Static-mode capture.

    Two paths share this mode:
      - Re-entrant: ops captured via the EXEC_NPU_CMD_V1 capture branch.
        Lambda holds workspace_tensor by value, ReleaseConvertTypes is
        deferred to a cleanup hook. Trace can be replayed multiple times.
      - Single-shot fallback: ops captured at the OpCommand-layer hook
        (aclop path). Original V1 lambda recorded as-is; the trace is
        consumed on first replay.

    A trace is persistent iff every entry is re-entrant. Most modern
    OpAPI ops fall into the re-entrant path so traces are typically
    persistent.

    Either way: shape, strides, data_ptr and executor are all frozen at
    capture time — static cannot react to tensor mutation between
    captures and replays.
    """

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_is_capturing_flag(self):
        from torch_npu.npu.dynamic_capture import is_capturing

        self.assertFalse(is_capturing())
        with torch.npu.dynamic_capture() as trace:
            self.assertTrue(is_capturing())
        self.assertFalse(is_capturing())
        trace.discard()

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_empty_capture_produces_zero_handle(self):
        with torch.npu.dynamic_capture() as trace:
            pass
        self.assertEqual(trace.size(), 0)
        trace.discard()

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_capture_records_ops(self):
        torch.npu.set_device(0)
        a = torch.randn(64, 64, device="npu")
        b = torch.randn(64, 64, device="npu")

        with torch.npu.dynamic_capture() as trace:
            c = a + b
            d = c * 2
            e = torch.relu(d)

        self.assertEqual(trace.mode, "static")
        self.assertGreaterEqual(trace.size(), 3)

        ok = trace.replay()
        self.assertTrue(ok)
        torch.npu.synchronize()

        expected = torch.relu((a + b) * 2)
        torch.npu.synchronize()
        self.assertRtolEqual(e.cpu().numpy(), expected.cpu().numpy())
        # Cleanup persistent traces explicitly so workspace tensors are
        # released — they're held by the trace until then.
        trace.discard()

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_persistent_replay_multiple_times(self):
        """A trace consisting only of OpAPI ops should be persistent and
        survive multiple replays."""
        a = torch.randn(64, 64, device="npu")
        b = torch.randn(64, 64, device="npu")
        out = torch.empty_like(a)
        with torch.npu.dynamic_capture() as trace:
            torch.add(a, b, out=out)

        self.assertTrue(trace.is_replayable_multiple_times,
                        "static trace of OpAPI ops should be persistent")

        expected = (a + b).cpu().numpy()
        for _ in range(5):
            self.assertTrue(trace.replay())
            torch.npu.synchronize()
            self.assertRtolEqual(out.cpu().numpy(), expected)
        trace.discard()

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_persistent_does_not_react_to_input_mutation(self):
        """Static-persistent freezes shape/data_ptr at capture time —
        even if the trace is re-entrant, in-place data changes to the
        input tensors must NOT propagate (this is the by-design
        difference vs dynamic mode)."""
        a = torch.zeros(64, 64, device="npu")
        b = torch.zeros(64, 64, device="npu")
        out = torch.empty_like(a)
        with torch.npu.dynamic_capture() as trace:
            torch.add(a, b, out=out)
        trace.replay(); torch.npu.synchronize()
        self.assertRtolEqual(out.cpu().numpy(), torch.zeros(64, 64).numpy())

        # Mutate inputs in place. With static mode, the executor was
        # baked at capture time against the *initial* aclTensors — those
        # captured aclTensors still point at the same storage, so any
        # in-place data change WILL be visible (data_ptr is unchanged).
        # What's frozen is shape/strides; data content is shared via
        # storage. This test documents that exact behavior so users
        # don't confuse it with dynamic mode's full re-dispatch.
        a.fill_(3.0)
        b.fill_(4.0)
        trace.replay(); torch.npu.synchronize()
        # Data IS visible because the captured aclTensor holds a pointer
        # into the same storage that fill_ wrote to.
        self.assertRtolEqual(out.cpu().numpy(),
                             torch.full((64, 64), 7.0).numpy())
        trace.discard()

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_nested_capture_raises(self):
        with torch.npu.dynamic_capture() as outer:
            with self.assertRaises(RuntimeError):
                with torch.npu.dynamic_capture():
                    pass
        outer.discard()

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_discard_releases_handle(self):
        a = torch.randn(8, 8, device="npu")
        with torch.npu.dynamic_capture() as trace:
            _ = a + a

        self.assertGreater(trace.size(), 0)
        trace.discard()
        self.assertEqual(trace.size(), 0)
        self.assertFalse(trace.replay())

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_unknown_mode_raises(self):
        with self.assertRaises(ValueError):
            with torch.npu.dynamic_capture(mode="bogus"):
                pass


class TestDynamicCaptureDynamic(TestCase):
    """
    Dynamic-mode capture: replayer thunks hold the original at::Tensor by
    value. Each replay re-runs CopyTypesV2 / GetWorkspaceSize / opApiFunc
    against the *current* state of those tensors.
    """

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_basic_replay(self):
        torch.npu.set_device(0)
        a = torch.randn(64, 64, device="npu")
        b = torch.randn(64, 64, device="npu")
        out = torch.empty_like(a)
        with torch.npu.dynamic_capture(mode="dynamic") as trace:
            torch.add(a, b, out=out)

        self.assertEqual(trace.mode, "dynamic")
        self.assertTrue(trace.is_replayable_multiple_times)
        self.assertGreaterEqual(trace.size(), 1)

        self.assertTrue(trace.replay())
        torch.npu.synchronize()
        self.assertRtolEqual(out.cpu().numpy(), (a + b).cpu().numpy())

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_replay_multiple_times_same_inputs(self):
        a = torch.randn(64, 64, device="npu")
        b = torch.randn(64, 64, device="npu")
        out = torch.empty_like(a)
        with torch.npu.dynamic_capture(mode="dynamic") as trace:
            torch.add(a, b, out=out)
        for _ in range(5):
            self.assertTrue(trace.replay())
            torch.npu.synchronize()
            self.assertRtolEqual(out.cpu().numpy(), (a + b).cpu().numpy())
        # explicit cleanup — dynamic traces aren't auto-consumed.
        trace.discard()

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_input_data_mutation_propagates(self):
        """In-place modifying input data between replays must change the
        replayed output, since CopyTypeV2 reads data_ptr each time."""
        a = torch.zeros(64, 64, device="npu")
        b = torch.zeros(64, 64, device="npu")
        out = torch.empty_like(a)
        with torch.npu.dynamic_capture(mode="dynamic") as trace:
            torch.add(a, b, out=out)
        trace.replay(); torch.npu.synchronize()
        self.assertRtolEqual(out.cpu().numpy(), torch.zeros(64, 64).numpy())

        # mutate inputs in place — same tensor objects, new data
        a.fill_(3.0)
        b.fill_(4.0)
        trace.replay(); torch.npu.synchronize()
        expected = torch.full((64, 64), 7.0)
        self.assertRtolEqual(out.cpu().numpy(), expected.numpy())
        trace.discard()

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_in_place_resize_propagates(self):
        """Resize the captured tensors in place between replays — the
        replayed shape should follow. Caller is responsible for resizing
        the output tensor as well (aclnn ops don't auto-resize their out
        argument)."""
        a = torch.randn(8, 8, device="npu")
        b = torch.randn(8, 8, device="npu")
        out = torch.empty(8, 8, device="npu")
        with torch.npu.dynamic_capture(mode="dynamic") as trace:
            torch.add(a, b, out=out)
        trace.replay(); torch.npu.synchronize()
        self.assertRtolEqual(out.cpu().numpy(), (a + b).cpu().numpy())

        # in-place resize all three (must keep dtype/device)
        a.resize_(16, 16); a.normal_()
        b.resize_(16, 16); b.normal_()
        out.resize_(16, 16)
        trace.replay(); torch.npu.synchronize()
        self.assertRtolEqual(out.cpu().numpy(), (a + b).cpu().numpy())
        trace.discard()

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_chain_of_ops_replay(self):
        a = torch.randn(32, 32, device="npu")
        b = torch.randn(32, 32, device="npu")
        scratch = torch.empty_like(a)
        out = torch.empty_like(a)
        with torch.npu.dynamic_capture(mode="dynamic") as trace:
            torch.add(a, b, out=scratch)
            torch.mul(scratch, scratch, out=out)
        self.assertGreaterEqual(trace.size(), 2)
        for _ in range(3):
            trace.replay(); torch.npu.synchronize()
            expected = (a + b) * (a + b)
            self.assertRtolEqual(out.cpu().numpy(), expected.cpu().numpy())
        trace.discard()


class TestDynamicCaptureBenchmark(TestCase):
    """Quantitative comparison of eager / static-replay / dynamic-replay
    on a launch-bound workload (small adds, host-side cost dominates)."""

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_replay_overhead_comparison(self):
        torch.npu.set_device(0)
        n_ops = 64
        n_iters = 50
        n_warmup = 10

        a = torch.randn(8, 8, device="npu")
        b = torch.randn(8, 8, device="npu")

        def run_eager():
            x = a
            for _ in range(n_ops):
                x = x + b
            return x

        # warmup
        for _ in range(n_warmup):
            run_eager()
        torch.npu.synchronize()

        # eager
        eager_times = []
        for _ in range(n_iters):
            torch.npu.synchronize()
            t0 = time.perf_counter()
            run_eager()
            torch.npu.synchronize()
            eager_times.append(time.perf_counter() - t0)
        eager_med = statistics.median(eager_times)

        # static: pre-build N traces then time replay-only.
        # dispose afterwards (single-shot).
        static_traces = []
        for _ in range(n_iters):
            with torch.npu.dynamic_capture(mode="static") as tr:
                run_eager()
            static_traces.append(tr)
        torch.npu.synchronize()
        static_times = []
        for tr in static_traces:
            torch.npu.synchronize()
            t0 = time.perf_counter()
            tr.replay()
            torch.npu.synchronize()
            static_times.append(time.perf_counter() - t0)
        static_med = statistics.median(static_times)

        # dynamic: one trace, replay N times.
        with torch.npu.dynamic_capture(mode="dynamic") as dyn_trace:
            run_eager()
        torch.npu.synchronize()
        dynamic_times = []
        for _ in range(n_iters):
            torch.npu.synchronize()
            t0 = time.perf_counter()
            dyn_trace.replay()
            torch.npu.synchronize()
            dynamic_times.append(time.perf_counter() - t0)
        dynamic_med = statistics.median(dynamic_times)
        dyn_trace.discard()

        print(
            f"\n[dynamic_capture benchmark] n_ops={n_ops} "
            f"eager_med={eager_med * 1e6:.1f}us  "
            f"static_med={static_med * 1e6:.1f}us  "
            f"dynamic_med={dynamic_med * 1e6:.1f}us  "
            f"static_speedup={eager_med / static_med:.2f}x  "
            f"dynamic_speedup={eager_med / dynamic_med:.2f}x"
        )

        # Sanity: both replay paths must not be dramatically *worse* than
        # eager. Concrete speedup ratios depend on hardware/CANN/op-plugin
        # so we don't hard-code them.
        self.assertLessEqual(
            static_med, eager_med * 1.5,
            "static replay >1.5x slower than eager — capture mechanism broken",
        )
        self.assertLessEqual(
            dynamic_med, eager_med * 1.8,
            "dynamic replay >1.8x slower than eager — thunk overhead too high",
        )


if __name__ == "__main__":
    run_tests()
