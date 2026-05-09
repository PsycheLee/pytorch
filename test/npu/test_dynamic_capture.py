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


# -----------------------------------------------------------------------------
# A note on tensor-lifetime safety in static mode
# -----------------------------------------------------------------------------
# Static capture holds at::Tensor *via raw aclTensor pointers*, not via
# at::Tensor refcount. So a captured op's input/output storages must stay
# alive between capture and replay through *some other* reference — usually
# a Python name or an explicitly-allocated buffer.
#
# Single-op functional style is always safe::
#
#     out = a + b      # `out` is bound to a Python name -> storage stays alive
#
# Multi-op chains with named intermediates are safe::
#
#     c = a + b
#     d = c * 2        # `c` and `d` both held by Python
#
# Multi-op chains where intermediates are anonymous are *unsafe* in static
# mode, because each iteration drops the previous tensor's only reference::
#
#     x = a
#     for _ in range(N):
#         x = x + b    # previous x's storage may be freed before replay
#
# These tests stick to the first two patterns. The benchmark, which would
# otherwise hit the unsafe pattern, uses an in-place chain on a caller-owned
# buffer instead. Dynamic mode is immune — its thunks own at::Tensor copies.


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

    Either way: shape, strides and the captured aclTensor's data_ptr are
    frozen at capture time. In-place data writes to the input tensors'
    storage *do* propagate (the aclTensor still points there); shape /
    stride changes do *not*.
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

        # functional style with named intermediates — c, d, e all stay
        # alive in the test scope so their storages can't be reclaimed
        # between capture and replay.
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
        with torch.npu.dynamic_capture() as trace:
            out = a + b

        self.assertTrue(trace.is_replayable_multiple_times,
                        "static trace of OpAPI ops should be persistent")

        expected = (a + b).cpu().numpy()
        for _ in range(5):
            self.assertTrue(trace.replay())
            torch.npu.synchronize()
            self.assertRtolEqual(out.cpu().numpy(), expected)
        trace.discard()

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_in_place_input_data_propagates_through_storage(self):
        """Static-persistent freezes shape / strides at capture time, but
        the captured aclTensors still hold pointers into the original
        input storages. So in-place data writes to those storages
        (e.g. fill_) DO show up across replays — the aclTensor is reading
        the same memory, just with new contents. Shape / stride changes
        would NOT propagate; that's dynamic mode's job."""
        a = torch.zeros(64, 64, device="npu")
        b = torch.zeros(64, 64, device="npu")
        with torch.npu.dynamic_capture() as trace:
            out = a + b
        trace.replay(); torch.npu.synchronize()
        self.assertRtolEqual(out.cpu().numpy(), torch.zeros(64, 64).numpy())

        # Mutate inputs in place. Same tensor objects, same storages,
        # new data — the captured aclTensor for `a` still points at a's
        # storage, and aclnnAdd reads the new content from there.
        a.fill_(3.0)
        b.fill_(4.0)
        trace.replay(); torch.npu.synchronize()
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
    value (refcount +1, sharing storage). Each replay re-runs CopyTypesV2
    / GetWorkspaceSize / opApiFunc against the *current* state of those
    tensors, so in-place shape and data changes propagate.
    """

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_basic_replay(self):
        torch.npu.set_device(0)
        a = torch.randn(64, 64, device="npu")
        b = torch.randn(64, 64, device="npu")
        with torch.npu.dynamic_capture(mode="dynamic") as trace:
            out = a + b

        self.assertEqual(trace.mode, "dynamic")
        self.assertTrue(trace.is_replayable_multiple_times)
        self.assertGreaterEqual(trace.size(), 1)

        # NB: until trace.replay() runs, `out`'s storage was allocated
        # but its contents are undefined — the aclnnAdd that fills it
        # was deferred. This is intentional capture-replay semantics.
        self.assertTrue(trace.replay())
        torch.npu.synchronize()
        self.assertRtolEqual(out.cpu().numpy(), (a + b).cpu().numpy())
        trace.discard()

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_replay_multiple_times_same_inputs(self):
        a = torch.randn(64, 64, device="npu")
        b = torch.randn(64, 64, device="npu")
        with torch.npu.dynamic_capture(mode="dynamic") as trace:
            out = a + b
        for _ in range(5):
            self.assertTrue(trace.replay())
            torch.npu.synchronize()
            self.assertRtolEqual(out.cpu().numpy(), (a + b).cpu().numpy())
        trace.discard()

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_input_data_mutation_propagates(self):
        """In-place modifying input data between replays must change the
        replayed output, since CopyTypeV2 reads data_ptr each time."""
        a = torch.zeros(64, 64, device="npu")
        b = torch.zeros(64, 64, device="npu")
        with torch.npu.dynamic_capture(mode="dynamic") as trace:
            out = a + b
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
        the output tensor too (it was allocated at capture time with the
        old shape)."""
        a = torch.randn(8, 8, device="npu")
        b = torch.randn(8, 8, device="npu")
        with torch.npu.dynamic_capture(mode="dynamic") as trace:
            # `out` here is a fresh (8, 8) tensor allocated by the
            # functional-add path; we'll resize it in place below.
            out = a + b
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
        with torch.npu.dynamic_capture(mode="dynamic") as trace:
            scratch = a + b
            out = scratch * scratch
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

        # In-place chain on a caller-owned buffer: every captured op
        # writes back to `buf`, so all aclTensors point at storage that
        # `buf`'s Python reference keeps alive across capture and
        # replay. Functional `x = x + b` style would drop intermediates'
        # only references after each iteration and trip the static-mode
        # storage-lifetime hazard described at the top of this file.
        def run_inplace(buf):
            buf.copy_(a)
            for _ in range(n_ops):
                buf.add_(b)

        # warmup
        warm = a.clone()
        for _ in range(n_warmup):
            run_inplace(warm)
        torch.npu.synchronize()

        # eager
        eager_times = []
        for _ in range(n_iters):
            torch.npu.synchronize()
            t0 = time.perf_counter()
            run_inplace(warm)
            torch.npu.synchronize()
            eager_times.append(time.perf_counter() - t0)
        eager_med = statistics.median(eager_times)

        # static: pre-build N traces, one private buffer per trace so
        # traces don't share state on replay.
        static_traces = []
        static_bufs = []
        for _ in range(n_iters):
            buf = a.clone()
            with torch.npu.dynamic_capture(mode="static") as tr:
                run_inplace(buf)
            static_traces.append(tr)
            static_bufs.append(buf)
        torch.npu.synchronize()
        static_times = []
        for tr in static_traces:
            torch.npu.synchronize()
            t0 = time.perf_counter()
            tr.replay()
            torch.npu.synchronize()
            static_times.append(time.perf_counter() - t0)
        static_med = statistics.median(static_times)
        for tr in static_traces:
            tr.discard()

        # dynamic: one trace, replay N times.
        dyn_buf = a.clone()
        with torch.npu.dynamic_capture(mode="dynamic") as dyn_trace:
            run_inplace(dyn_buf)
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
            f"\n[dynamic_capture] n_ops={n_ops} "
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


class TestDynamicCaptureFFNBenchmark(TestCase):
    """Compute-bound benchmark: SwiGLU FFN, the FFN block used by DeepSeek
    V3 / V4, LLaMA, Qwen, Mistral and most modern LLMs.

        intermediate = silu(x @ W_gate) * (x @ W_up)
        out          = intermediate @ W_down

    Three matmuls dominate wall time (per token: O(2 * hidden *
    intermediate * 3) = ~12 * hidden * intermediate FLOPs), with a SiLU +
    Hadamard product in between. This is the workload pattern the
    capture/replay machinery would actually be used for in inference;
    it complements the launch-bound TestDynamicCaptureBenchmark that
    targets the host-side dispatch cost specifically.

    Each DeepSeek MoE expert is exactly this block (different
    intermediate-size between shared and routed experts, but the
    structure is identical), so the SwiGLU FFN microbenchmark is also
    representative of the per-expert MoE inner loop.
    """

    @staticmethod
    def _make_swiglu(hidden_size, intermediate_size, batch_seq, dtype):
        torch.manual_seed(0)
        x = torch.randn(batch_seq, hidden_size, device="npu", dtype=dtype)
        w_gate = (torch.randn(hidden_size, intermediate_size,
                              device="npu", dtype=dtype) * 0.02)
        w_up = (torch.randn(hidden_size, intermediate_size,
                            device="npu", dtype=dtype) * 0.02)
        w_down = (torch.randn(intermediate_size, hidden_size,
                              device="npu", dtype=dtype) * 0.02)

        def ffn():
            gate = torch.matmul(x, w_gate)
            up = torch.matmul(x, w_up)
            inter = torch.nn.functional.silu(gate) * up
            return torch.matmul(inter, w_down)

        return ffn

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_swiglu_ffn_correctness(self):
        """Static and dynamic replay must match eager numerical output."""
        torch.npu.set_device(0)
        ffn = self._make_swiglu(
            hidden_size=1024, intermediate_size=4096,
            batch_seq=32, dtype=torch.float16)

        expected = ffn()
        torch.npu.synchronize()
        expected_cpu = expected.cpu().numpy()

        with torch.npu.dynamic_capture(mode="static") as static_trace:
            out_static = ffn()
        self.assertTrue(static_trace.is_replayable_multiple_times)
        static_trace.replay()
        torch.npu.synchronize()
        self.assertRtolEqual(out_static.cpu().numpy(), expected_cpu, prec16=0.05)
        # second replay still correct
        static_trace.replay()
        torch.npu.synchronize()
        self.assertRtolEqual(out_static.cpu().numpy(), expected_cpu, prec16=0.05)
        static_trace.discard()

        with torch.npu.dynamic_capture(mode="dynamic") as dyn_trace:
            out_dyn = ffn()
        for _ in range(3):
            dyn_trace.replay()
            torch.npu.synchronize()
            self.assertRtolEqual(out_dyn.cpu().numpy(), expected_cpu, prec16=0.05)
        dyn_trace.discard()

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_swiglu_ffn_replay_overhead(self):
        """Wall-time comparison on a compute-bound SwiGLU FFN. With
        matmuls dominating, replay paths should be at least on par with
        eager — any large regression means the replay machinery is
        adding significant per-call overhead."""
        torch.npu.set_device(0)
        hidden_size = 1024
        intermediate_size = 4096
        batch_seq = 32
        n_warmup = 10
        n_iters = 50

        ffn = self._make_swiglu(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            batch_seq=batch_seq,
            dtype=torch.float16)

        # warmup (also fills PTACache for the matmul / silu / mul ops so
        # eager itself isn't penalised by first-call cache misses)
        for _ in range(n_warmup):
            ffn()
        torch.npu.synchronize()

        # eager
        eager_times = []
        for _ in range(n_iters):
            torch.npu.synchronize()
            t0 = time.perf_counter()
            ffn()
            torch.npu.synchronize()
            eager_times.append(time.perf_counter() - t0)
        eager_med = statistics.median(eager_times)

        # static replay — capture once, replay n_iters times
        with torch.npu.dynamic_capture(mode="static") as static_trace:
            ffn()
        torch.npu.synchronize()
        self.assertTrue(static_trace.is_replayable_multiple_times)
        static_times = []
        for _ in range(n_iters):
            torch.npu.synchronize()
            t0 = time.perf_counter()
            static_trace.replay()
            torch.npu.synchronize()
            static_times.append(time.perf_counter() - t0)
        static_med = statistics.median(static_times)
        static_trace.discard()

        # dynamic replay — capture once, replay n_iters times
        with torch.npu.dynamic_capture(mode="dynamic") as dyn_trace:
            ffn()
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

        flops_per_call = 2.0 * batch_seq * hidden_size * intermediate_size * 3
        eager_tflops = flops_per_call / eager_med / 1e12
        print(
            f"\n[swiglu_ffn benchmark] "
            f"hidden={hidden_size}, intermediate={intermediate_size}, "
            f"batch_seq={batch_seq}, dtype=fp16\n"
            f"  eager_med   = {eager_med * 1e6:.1f} us  ({eager_tflops:.1f} TFLOPS)\n"
            f"  static_med  = {static_med * 1e6:.1f} us  "
            f"speedup = {eager_med / static_med:.2f}x\n"
            f"  dynamic_med = {dynamic_med * 1e6:.1f} us  "
            f"speedup = {eager_med / dynamic_med:.2f}x"
        )

        # On a compute-bound workload device time dominates and host
        # savings are typically small. We only assert no major regression.
        self.assertLessEqual(
            static_med, eager_med * 1.3,
            "static replay >1.3x slower than eager on FFN — replay path regressed",
        )
        self.assertLessEqual(
            dynamic_med, eager_med * 1.5,
            "dynamic replay >1.5x slower than eager on FFN — replay path regressed",
        )


if __name__ == "__main__":
    run_tests()
