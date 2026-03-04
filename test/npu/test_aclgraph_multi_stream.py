import unittest

import torch
import torch.nn as nn

import torch_npu
from torch_npu.testing.common_utils import SupportedDevices
from torch_npu.testing.testcase import TestCase, run_tests


class MultiStreamModel(nn.Module):
    """Model that uses a side stream internally for parallel computation."""

    def __init__(self, dim):
        super().__init__()
        self.w1 = nn.Linear(dim, dim, bias=False)
        self.w2 = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        side_stream = torch.npu.Stream()
        # Branch A on current stream
        branch_a = self.w1(x)

        # Branch B on side stream
        side_stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(side_stream):
            branch_b = self.w2(x)
        torch.npu.current_stream().wait_stream(side_stream)

        return branch_a + branch_b


class MultiStreamChainModel(nn.Module):
    """Model that ping-pongs computation between two streams."""

    def __init__(self, dim):
        super().__init__()
        self.w1 = nn.Linear(dim, dim, bias=False)
        self.w2 = nn.Linear(dim, dim, bias=False)
        self.w3 = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        side_stream = torch.npu.Stream()

        # Stage 1: current stream
        h = torch.relu(self.w1(x))

        # Stage 2: side stream
        side_stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(side_stream):
            h = torch.relu(self.w2(h))
        torch.npu.current_stream().wait_stream(side_stream)

        # Stage 3: back to current stream
        return self.w3(h)


class MultiStreamConcatModel(nn.Module):
    """Model that runs two branches on separate streams and concatenates results."""

    def __init__(self, dim):
        super().__init__()
        self.w1 = nn.Linear(dim, dim, bias=False)
        self.w2 = nn.Linear(dim, dim, bias=False)

    def forward(self, x):
        side_stream = torch.npu.Stream()

        side_stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(side_stream):
            branch_b = self.w2(x)

        branch_a = self.w1(x)

        torch.npu.current_stream().wait_stream(side_stream)
        return torch.cat([branch_a, branch_b], dim=-1)


class TestAclgraphMultiStream(TestCase):
    """Test aclgraph capture and replay with two streams participating in computation."""

    @SupportedDevices(['Ascend910B'])
    def test_two_stream_capture_basic(self):
        """
        Test that aclgraph correctly captures and replays a graph where
        computation is split across two streams with event-based synchronization.

        Flow:
          capture_stream: matmul(a, b) -> result1
                          record event1
          side_stream:    wait event1
                          matmul(result1, c) -> result2
                          record event2
          capture_stream: wait event2
                          add(result1, result2) -> output
        """
        torch.npu.set_device(0)

        M, K, N = 64, 128, 64

        a = torch.randn(M, K, dtype=torch.float16, device="npu")
        b = torch.randn(K, N, dtype=torch.float16, device="npu")
        c = torch.randn(N, N, dtype=torch.float16, device="npu")

        # Eager reference
        ref1 = torch.matmul(a, b)
        ref2 = torch.matmul(ref1, c)
        ref_output = ref1 + ref2

        # Static buffers for graph capture
        static_a = a.clone()
        static_b = b.clone()
        static_c = c.clone()

        capture_stream = torch.npu.Stream()
        side_stream = torch.npu.Stream()
        g = torch.npu.NPUGraph()

        # Warmup on both streams
        capture_stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(capture_stream):
            for _ in range(3):
                s1 = torch.matmul(static_a, static_b)
            with torch.npu.stream(side_stream):
                side_stream.wait_stream(capture_stream)
                for _ in range(3):
                    s2 = torch.matmul(s1, static_c)
                capture_stream.wait_stream(side_stream)
            for _ in range(3):
                _ = s1 + s2
        torch.npu.current_stream().wait_stream(capture_stream)
        torch.npu.synchronize()

        # Capture
        with torch.npu.stream(capture_stream):
            with torch.npu.graph(g, stream=capture_stream):
                result1 = torch.matmul(static_a, static_b)

                # Switch to side_stream for second matmul
                side_stream.wait_stream(capture_stream)
                with torch.npu.stream(side_stream):
                    result2 = torch.matmul(result1, static_c)
                capture_stream.wait_stream(side_stream)

                output = result1 + result2

        # Replay
        g.replay()
        torch.npu.synchronize()

        self.assertRtolEqual(output.cpu(), ref_output.cpu(), prec16=1e-3)

        # Replay with new data
        a2 = torch.randn(M, K, dtype=torch.float16, device="npu")
        b2 = torch.randn(K, N, dtype=torch.float16, device="npu")
        c2 = torch.randn(N, N, dtype=torch.float16, device="npu")

        ref1_2 = torch.matmul(a2, b2)
        ref2_2 = torch.matmul(ref1_2, c2)
        ref_output_2 = ref1_2 + ref2_2

        static_a.copy_(a2)
        static_b.copy_(b2)
        static_c.copy_(c2)

        g.replay()
        torch.npu.synchronize()

        self.assertRtolEqual(output.cpu(), ref_output_2.cpu(), prec16=1e-3)

    @SupportedDevices(['Ascend910B'])
    def test_two_stream_capture_parallel_compute(self):
        """
        Test aclgraph with two streams doing independent parallel computation
        then merging results on the capture stream.

        Flow:
          capture_stream: compute input_data
                          record event_ready
          side_stream:    wait event_ready
                          branch_b = matmul(input_data, weight_b)
                          record event_side_done
          capture_stream: branch_a = matmul(input_data, weight_a)
                          wait event_side_done
                          output = branch_a + branch_b
        """
        torch.npu.set_device(0)

        M, K, N = 32, 64, 32

        input_data = torch.randn(M, K, dtype=torch.float16, device="npu")
        weight_a = torch.randn(K, N, dtype=torch.float16, device="npu")
        weight_b = torch.randn(K, N, dtype=torch.float16, device="npu")

        # Eager reference
        ref_a = torch.matmul(input_data, weight_a)
        ref_b = torch.matmul(input_data, weight_b)
        ref_output = ref_a + ref_b

        # Static buffers
        static_input = input_data.clone()
        static_wa = weight_a.clone()
        static_wb = weight_b.clone()

        capture_stream = torch.npu.Stream()
        side_stream = torch.npu.Stream()
        g = torch.npu.NPUGraph()

        # Warmup
        capture_stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(capture_stream):
            for _ in range(3):
                wa_out = torch.matmul(static_input, static_wa)
            with torch.npu.stream(side_stream):
                side_stream.wait_stream(capture_stream)
                for _ in range(3):
                    wb_out = torch.matmul(static_input, static_wb)
                capture_stream.wait_stream(side_stream)
            for _ in range(3):
                _ = wa_out + wb_out
        torch.npu.current_stream().wait_stream(capture_stream)
        torch.npu.synchronize()

        # Capture graph with parallel branches on two streams
        with torch.npu.stream(capture_stream):
            with torch.npu.graph(g, stream=capture_stream):
                # Side stream computes branch_b in parallel
                side_stream.wait_stream(capture_stream)
                with torch.npu.stream(side_stream):
                    branch_b = torch.matmul(static_input, static_wb)

                # Capture stream computes branch_a
                branch_a = torch.matmul(static_input, static_wa)

                # Wait for side stream, then merge
                capture_stream.wait_stream(side_stream)
                output = branch_a + branch_b

        # Replay
        g.replay()
        torch.npu.synchronize()

        self.assertRtolEqual(output.cpu(), ref_output.cpu(), prec16=1e-3)

        # Replay with new data to verify graph reuse
        new_input = torch.randn(M, K, dtype=torch.float16, device="npu")
        new_wa = torch.randn(K, N, dtype=torch.float16, device="npu")
        new_wb = torch.randn(K, N, dtype=torch.float16, device="npu")

        ref_a2 = torch.matmul(new_input, new_wa)
        ref_b2 = torch.matmul(new_input, new_wb)
        ref_output2 = ref_a2 + ref_b2

        static_input.copy_(new_input)
        static_wa.copy_(new_wa)
        static_wb.copy_(new_wb)

        g.replay()
        torch.npu.synchronize()

        self.assertRtolEqual(output.cpu(), ref_output2.cpu(), prec16=1e-3)

    @SupportedDevices(['Ascend910B'])
    def test_two_stream_capture_chain(self):
        """
        Test aclgraph with computation alternating between two streams
        multiple times (ping-pong pattern).

        Flow:
          capture_stream: linear1 -> relu
          side_stream:    linear2 -> relu
          capture_stream: linear3 -> output
        """
        torch.npu.set_device(0)

        batch, dim = 32, 64

        x = torch.randn(batch, dim, dtype=torch.float16, device="npu")
        w1 = torch.randn(dim, dim, dtype=torch.float16, device="npu")
        w2 = torch.randn(dim, dim, dtype=torch.float16, device="npu")
        w3 = torch.randn(dim, dim, dtype=torch.float16, device="npu")

        # Eager reference
        r1 = torch.relu(torch.matmul(x, w1))
        r2 = torch.relu(torch.matmul(r1, w2))
        ref_output = torch.matmul(r2, w3)

        # Static buffers
        static_x = x.clone()
        static_w1 = w1.clone()
        static_w2 = w2.clone()
        static_w3 = w3.clone()

        capture_stream = torch.npu.Stream()
        side_stream = torch.npu.Stream()
        g = torch.npu.NPUGraph()

        # Warmup
        capture_stream.wait_stream(torch.npu.current_stream())
        with torch.npu.stream(capture_stream):
            for _ in range(3):
                t1 = torch.relu(torch.matmul(static_x, static_w1))
            with torch.npu.stream(side_stream):
                side_stream.wait_stream(capture_stream)
                for _ in range(3):
                    t2 = torch.relu(torch.matmul(t1, static_w2))
                capture_stream.wait_stream(side_stream)
            for _ in range(3):
                _ = torch.matmul(t2, static_w3)
        torch.npu.current_stream().wait_stream(capture_stream)
        torch.npu.synchronize()

        # Capture with ping-pong between streams
        with torch.npu.stream(capture_stream):
            with torch.npu.graph(g, stream=capture_stream):
                # Stage 1: capture_stream
                h1 = torch.relu(torch.matmul(static_x, static_w1))

                # Stage 2: side_stream
                side_stream.wait_stream(capture_stream)
                with torch.npu.stream(side_stream):
                    h2 = torch.relu(torch.matmul(h1, static_w2))
                capture_stream.wait_stream(side_stream)

                # Stage 3: back to capture_stream
                output = torch.matmul(h2, static_w3)

        # Replay and verify
        g.replay()
        torch.npu.synchronize()

        self.assertRtolEqual(output.cpu(), ref_output.cpu(), prec16=1e-3)

        # Verify with new data
        x2 = torch.randn(batch, dim, dtype=torch.float16, device="npu")
        r1_2 = torch.relu(torch.matmul(x2, w1))
        r2_2 = torch.relu(torch.matmul(r1_2, w2))
        ref_output2 = torch.matmul(r2_2, w3)

        static_x.copy_(x2)

        g.replay()
        torch.npu.synchronize()

        self.assertRtolEqual(output.cpu(), ref_output2.cpu(), prec16=1e-3)


class TestCompileAclgraphMultiStream(TestCase):
    """
    Test torch.compile with cudagraphs enabled when the model internally
    uses multiple streams. Since _graph_tree.py only captures on a single
    dedicated stream, side-stream operations may not be captured into the graph.
    These tests verify whether the compile + cudagraph path produces correct
    results under multi-stream scenarios.
    """

    def tearDown(self):
        torch._dynamo.reset()
        super().tearDown()

    @SupportedDevices(['Ascend910B'])
    def test_compile_cudagraph_two_stream_parallel(self):
        """
        Compile a model that forks computation onto a side stream (parallel branches),
        then merges results. Verify correctness across multiple runs (warmup + record + replay).

        Model:
          current_stream: branch_a = w1(x)
          side_stream:    branch_b = w2(x)
          current_stream: output = branch_a + branch_b
        """
        torch.npu.set_device(0)
        batch, dim = 32, 64
        dtype = torch.float16

        model = MultiStreamModel(dim).to(dtype).npu()
        compiled_model = torch.compile(
            model, backend="inductor", dynamic=False,
            options={"triton.cudagraphs": True},
        )

        for i in range(3):
            x = torch.randn(batch, dim, dtype=dtype, device="npu")
            ref_output = model(x)
            compiled_output = compiled_model(x)
            self.assertRtolEqual(
                compiled_output.cpu(), ref_output.cpu(), prec16=1e-3,
                message=f"Mismatch at iteration {i}",
            )

    @SupportedDevices(['Ascend910B'])
    def test_compile_cudagraph_two_stream_chain(self):
        """
        Compile a model that ping-pongs computation between current stream and
        a side stream in a sequential chain pattern.

        Model:
          current_stream: h = relu(w1(x))
          side_stream:    h = relu(w2(h))
          current_stream: output = w3(h)
        """
        torch.npu.set_device(0)
        batch, dim = 32, 64
        dtype = torch.float16

        model = MultiStreamChainModel(dim).to(dtype).npu()
        compiled_model = torch.compile(
            model, backend="inductor", dynamic=False,
            options={"triton.cudagraphs": True},
        )

        for i in range(3):
            x = torch.randn(batch, dim, dtype=dtype, device="npu")
            ref_output = model(x)
            compiled_output = compiled_model(x)
            self.assertRtolEqual(
                compiled_output.cpu(), ref_output.cpu(), prec16=1e-3,
                message=f"Mismatch at iteration {i}",
            )

    @SupportedDevices(['Ascend910B'])
    def test_compile_cudagraph_two_stream_concat(self):
        """
        Compile a model where two branches run on separate streams and results
        are concatenated.

        Model:
          side_stream:    branch_b = w2(x)
          current_stream: branch_a = w1(x)
          current_stream: output = cat([branch_a, branch_b])
        """
        torch.npu.set_device(0)
        batch, dim = 32, 64
        dtype = torch.float16

        model = MultiStreamConcatModel(dim).to(dtype).npu()
        compiled_model = torch.compile(
            model, backend="inductor", dynamic=False,
            options={"triton.cudagraphs": True},
        )

        for i in range(3):
            x = torch.randn(batch, dim, dtype=dtype, device="npu")
            ref_output = model(x)
            compiled_output = compiled_model(x)
            self.assertRtolEqual(
                compiled_output.cpu(), ref_output.cpu(), prec16=1e-3,
                message=f"Mismatch at iteration {i}",
            )

    @SupportedDevices(['Ascend910B'])
    def test_compile_cudagraph_two_stream_parallel_fn(self):
        """
        Compile a plain function (not nn.Module) that uses two streams
        for parallel matmul branches.

        Function:
          current_stream: branch_a = matmul(x, wa)
          side_stream:    branch_b = matmul(x, wb)
          current_stream: output = branch_a + branch_b
        """
        torch.npu.set_device(0)
        M, K, N = 32, 64, 32
        dtype = torch.float16

        wa = torch.randn(K, N, dtype=dtype, device="npu")
        wb = torch.randn(K, N, dtype=dtype, device="npu")

        def two_stream_fn(x):
            side_stream = torch.npu.Stream()
            side_stream.wait_stream(torch.npu.current_stream())
            with torch.npu.stream(side_stream):
                branch_b = torch.matmul(x, wb)
            branch_a = torch.matmul(x, wa)
            torch.npu.current_stream().wait_stream(side_stream)
            return branch_a + branch_b

        compiled_fn = torch.compile(
            two_stream_fn, backend="inductor", dynamic=False,
            options={"triton.cudagraphs": True},
        )

        for i in range(3):
            x = torch.randn(M, K, dtype=dtype, device="npu")
            ref_output = two_stream_fn(x)
            compiled_output = compiled_fn(x)
            self.assertRtolEqual(
                compiled_output.cpu(), ref_output.cpu(), prec16=1e-3,
                message=f"Mismatch at iteration {i}",
            )


if __name__ == "__main__":
    run_tests()
