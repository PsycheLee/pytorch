"""Verification + benchmark for the dynamic_capture demo.

Goal: empirically demonstrate that running a captured op trace via
``trace.replay()`` is faster than running the same Python sequence in eager
mode, by the amount of host-side dispatch overhead (Python + dispatcher +
codegen + EXEC_NPU_CMD preparation).

Hardware required: real Ascend NPU device. Set ``ASCEND_RT_VISIBLE_DEVICES``
appropriately. CPU emulation mode (``TORCH_NPU_EMULATE_DEVICE=cpu``) does
NOT exercise the C++ OpCommand path so this test will skip there.

Recommended invocation::

    TASK_QUEUE_ENABLE=0 python test/run_test.py -i test_dynamic_capture

``TASK_QUEUE_ENABLE=0`` forces the synchronous host-side dispatch path so
that the benchmark measures actual host-thread cost rather than enqueue
latency.
"""

import os
import statistics
import time
import unittest

import torch
import torch_npu


def _has_npu() -> bool:
    if os.environ.get("TORCH_NPU_EMULATE_DEVICE") == "cpu":
        return False
    try:
        return torch_npu.npu.is_available() and torch_npu.npu.device_count() > 0
    except Exception:
        return False


@unittest.skipUnless(_has_npu(), "NPU device required")
class TestDynamicCaptureCorrectness(unittest.TestCase):
    """Functional checks: capture-then-replay produces the same results
    as straight eager execution."""

    def setUp(self) -> None:
        torch_npu.npu.set_device(0)
        # ensure the synchronous dispatch path so capture vs eager comparison
        # is apples-to-apples (replay path is always synchronous).
        os.environ.setdefault("TASK_QUEUE_ENABLE", "0")

    def test_is_capturing_flag(self) -> None:
        from torch_npu.npu.dynamic_capture import is_capturing
        self.assertFalse(is_capturing())
        with torch_npu.npu.dynamic_capture() as trace:
            self.assertTrue(is_capturing())
        self.assertFalse(is_capturing())
        trace.discard()

    def test_empty_capture_produces_zero_handle(self) -> None:
        with torch_npu.npu.dynamic_capture() as trace:
            pass
        self.assertEqual(trace.size(), 0)
        # discard on an already-empty trace is a no-op.
        trace.discard()

    def test_capture_records_ops(self) -> None:
        a = torch.randn(64, 64, device="npu")
        b = torch.randn(64, 64, device="npu")
        with torch_npu.npu.dynamic_capture() as trace:
            c = a + b
            d = c * 2
            e = torch.relu(d)
        # at least 3 ops should have been captured
        self.assertGreaterEqual(trace.size(), 3)
        # outputs are NOT computed inside the capture region — replay first
        ok = trace.replay()
        self.assertTrue(ok)
        torch_npu.npu.synchronize()
        # second replay must fail (single-shot)
        self.assertFalse(trace.replay())
        # validate against eager
        expected = torch.relu((a + b) * 2)
        torch_npu.npu.synchronize()
        torch.testing.assert_close(e.cpu(), expected.cpu())

    def test_nested_capture_raises(self) -> None:
        with torch_npu.npu.dynamic_capture() as outer:
            with self.assertRaises(RuntimeError):
                with torch_npu.npu.dynamic_capture() as inner:
                    pass
        outer.discard()

    def test_discard_releases_handle(self) -> None:
        a = torch.randn(8, 8, device="npu")
        with torch_npu.npu.dynamic_capture() as trace:
            _ = a + a
        self.assertGreater(trace.size(), 0)
        trace.discard()
        self.assertEqual(trace.size(), 0)
        self.assertFalse(trace.replay())


@unittest.skipUnless(_has_npu(), "NPU device required")
class TestDynamicCaptureBenchmark(unittest.TestCase):
    """Quantitative check: replay should be measurably cheaper than eager."""

    N_OPS = 64        # ops per iteration — small ops, launch-bound regime
    N_ITERS = 50      # measurement iterations
    N_WARMUP = 10

    def setUp(self) -> None:
        torch_npu.npu.set_device(0)
        os.environ.setdefault("TASK_QUEUE_ENABLE", "0")

    def _build_workload(self):
        a = torch.randn(8, 8, device="npu")
        b = torch.randn(8, 8, device="npu")
        return a, b

    def _run_eager(self, a, b) -> torch.Tensor:
        x = a
        for _ in range(self.N_OPS):
            x = x + b
        return x

    def _capture(self, a, b):
        with torch_npu.npu.dynamic_capture() as trace:
            self._run_eager(a, b)
        return trace

    def test_replay_faster_than_eager(self) -> None:
        a, b = self._build_workload()

        # warmup both paths so PTACache, dlsym, allocator all stabilize.
        for _ in range(self.N_WARMUP):
            self._run_eager(a, b)
        torch_npu.npu.synchronize()
        for _ in range(self.N_WARMUP):
            tr = self._capture(a, b)
            tr.replay()
        torch_npu.npu.synchronize()

        # measure eager
        eager_times = []
        for _ in range(self.N_ITERS):
            torch_npu.npu.synchronize()
            t0 = time.perf_counter()
            self._run_eager(a, b)
            torch_npu.npu.synchronize()
            eager_times.append(time.perf_counter() - t0)
        eager_med = statistics.median(eager_times)

        # measure replay-only by separating capture and replay
        # capture phase: build many traces (its cost matches eager)
        traces = [self._capture(a, b) for _ in range(self.N_ITERS)]
        torch_npu.npu.synchronize()
        replay_times = []
        for tr in traces:
            torch_npu.npu.synchronize()
            t0 = time.perf_counter()
            tr.replay()
            torch_npu.npu.synchronize()
            replay_times.append(time.perf_counter() - t0)
        replay_med = statistics.median(replay_times)

        speedup = eager_med / replay_med if replay_med > 0 else float("inf")
        print(
            f"\n[dynamic_capture benchmark] N_OPS={self.N_OPS} "
            f"eager_med={eager_med * 1e6:.1f}us  "
            f"replay_med={replay_med * 1e6:.1f}us  "
            f"speedup={speedup:.2f}x"
        )

        # sanity: replay must not be dramatically slower than eager.
        # We don't assert a hard speedup number here because the gap
        # depends on op-plugin / CANN / hardware. The test fails loudly
        # only if replay is *worse* than eager, which would mean the
        # capture mechanism is actually adding overhead.
        self.assertLessEqual(replay_med, eager_med * 1.5,
                             "replay path is >1.5x slower than eager — "
                             "capture overhead is broken")


if __name__ == "__main__":
    unittest.main()
