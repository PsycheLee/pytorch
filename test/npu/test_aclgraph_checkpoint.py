import torch
from torch.utils.checkpoint import checkpoint

import torch_npu
from torch_npu.testing.common_utils import SupportedDevices
from torch_npu.testing.testcase import TestCase, run_tests


class TestAclgraphCheckpoint(TestCase):
    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_graphsafe_set_get_rng_state(self):
        torch.npu.set_device(0)

        def create_states(generator):
            torch.rand(1, device="npu")
            generator.manual_seed(0)
            old_state = generator.graphsafe_get_state()
            new_state = generator.clone_state()
            return generator, old_state, new_state

        def register_states_to_graph(generator_state, graph):
            _, old_state, new_state = generator_state
            graph.register_generator_state(old_state)
            graph.register_generator_state(new_state)

        def perform_random_generation_steps(generator_state):
            generator, old_state, new_state = generator_state
            random_values = []

            generator.graphsafe_set_state(new_state)
            random_values.append(torch.rand(5, device="npu", generator=generator))

            generator.graphsafe_set_state(old_state)
            random_values.extend(
                [torch.rand(5, device="npu", generator=generator) for _ in range(2)]
            )

            return random_values

        def get_final_offsets_of_states(generator_state):
            _, old_state, new_state = generator_state
            return old_state.get_offset(), new_state.get_offset()

        generator = torch.Generator(device="npu")
        generator_state = create_states(generator)

        g = torch_npu.npu.NPUGraph()
        s = torch_npu.npu.Stream()
        default_generator_state = create_states(torch.npu.default_generators[0])
        register_states_to_graph(default_generator_state, g)

        with torch.npu.stream(s):
            g.capture_begin()
            graphed_random_values = perform_random_generation_steps(
                default_generator_state
            )
            g.capture_end()

        torch.npu.current_stream().wait_stream(s)
        for _ in range(3):
            random_values = perform_random_generation_steps(generator_state)
            g.replay()
            torch.npu.synchronize()

            self.assertEqual(
                get_final_offsets_of_states(generator_state),
                get_final_offsets_of_states(default_generator_state),
            )
            for eager_value, graphed_value in zip(random_values, graphed_random_values):
                self.assertEqual(eager_value.cpu(), graphed_value.cpu(), prec=0.0)

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_graph_get_set_rng_state_roundtrip(self):
        torch.npu.set_device(0)
        torch.npu.manual_seed(123)

        saved_state = torch.npu.get_rng_state()
        eager_first = torch.randn(16, device="npu")
        torch.npu.set_rng_state(saved_state)
        eager_second = torch.randn(16, device="npu")
        self.assertEqual(eager_first.cpu(), eager_second.cpu(), prec=0.0)

        torch.npu.manual_seed(123)
        g = torch_npu.npu.NPUGraph()
        with torch_npu.npu.graph(g):
            saved_state = torch.npu.get_rng_state()
            first = torch.randn(16, device="npu")
            torch.npu.set_rng_state(saved_state)
            second = torch.randn(16, device="npu")

        torch.npu.manual_seed(123)
        g.replay()
        torch.npu.synchronize()

        self.assertEqual(first.cpu(), eager_first.cpu(), prec=0.0)
        self.assertEqual(second.cpu(), eager_second.cpu(), prec=0.0)
        self.assertEqual(first.cpu(), second.cpu(), prec=0.0)

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_graph_rng_concurrent_replay_on_different_streams(self):
        torch.npu.set_device(0)
        seed = 1234
        shape = (64,)

        torch.npu.manual_seed(seed)
        ref0 = torch.randn(shape, device="npu")
        ref1 = torch.randn(shape, device="npu")

        torch.npu.manual_seed(seed)
        g0 = torch_npu.npu.NPUGraph()
        g1 = torch_npu.npu.NPUGraph()
        s_cap = torch_npu.npu.Stream()
        buf0 = torch.empty(shape, device="npu")
        buf1 = torch.empty(shape, device="npu")

        with torch.npu.stream(s_cap):
            g0.capture_begin()
            buf0.copy_(torch.randn_like(buf0))
            g0.capture_end()

        torch.npu.current_stream().wait_stream(s_cap)

        with torch.npu.stream(s_cap):
            g1.capture_begin()
            buf1.copy_(torch.randn_like(buf1))
            g1.capture_end()

        torch.npu.current_stream().wait_stream(s_cap)

        s0 = torch_npu.npu.Stream()
        s1 = torch_npu.npu.Stream()

        buf0.zero_()
        buf1.zero_()
        s0.wait_stream(torch.npu.current_stream())
        s1.wait_stream(torch.npu.current_stream())

        with torch.npu.stream(s0):
            g0.replay()
        with torch.npu.stream(s1):
            g1.replay()

        torch.npu.synchronize()

        self.assertEqual(buf0.cpu(), ref0.cpu(), prec=0.0)
        self.assertEqual(buf1.cpu(), ref1.cpu(), prec=0.0)

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_graph_checkpoint_preserve_rng_state(self):
        torch.npu.set_device(0)
        torch.npu.manual_seed(42)

        def fn(x):
            return x * torch.sigmoid(torch.randn(1, device="npu"))

        # Warm up the device RNG state so eager and graph paths start from
        # the same initialized generator state.
        fn(torch.ones(1, device="npu"))

        torch.npu.manual_seed(42)
        eager_in = torch.ones(1, device="npu", requires_grad=True)
        eager_out = checkpoint(
            fn, eager_in, use_reentrant=False, preserve_rng_state=True
        )
        (eager_in_grad,) = torch.autograd.grad(eager_out, eager_in)

        g = torch_npu.npu.NPUGraph()
        with torch_npu.npu.graph(g):
            graph_in = torch.ones(1, device="npu", requires_grad=True)
            graph_out = checkpoint(
                fn, graph_in, use_reentrant=False, preserve_rng_state=True
            )
            (graph_in_grad,) = torch.autograd.grad(graph_out, graph_in)

        torch.npu.manual_seed(42)
        g.replay()
        torch.npu.synchronize()

        self.assertEqual(eager_in_grad.cpu(), graph_in_grad.cpu(), prec=0.0)

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_graph_manual_seed_mismatch_raises(self):
        torch.npu.set_device(0)
        torch.npu.manual_seed(0)

        g = torch_npu.npu.NPUGraph()
        with self.assertRaisesRegex(
            RuntimeError,
            "NPUGeneratorImpl::set_current_seed can be called during stream "
            "capture only if new seed is the same as the original seed.",
        ):
            with torch_npu.npu.graph(g):
                torch.npu.manual_seed(1)

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_graph_rng_after_failed_capture(self):
        torch.npu.set_device(0)
        stream = torch_npu.npu.Stream()
        graph = torch_npu.npu.NPUGraph()
        x = torch.ones(1, device="npu")

        with torch.npu.stream(stream):
            graph.capture_begin()
            with self.assertRaises(RuntimeError):
                (x + 1).item()
            try:
                graph.capture_end()
            except RuntimeError:
                # CUDA currently raises here because the capture becomes
                # invalidated. On NPU this may still succeed, but either way
                # the cleanup path must leave RNG and capture usable.
                pass

        torch.npu.current_stream().wait_stream(stream)

        result = torch.randn(4, device="npu")
        self.assertEqual(result.shape, (4,))

        new_graph = torch_npu.npu.NPUGraph()
        buf = torch.empty(4, device="npu")
        with torch.npu.stream(stream):
            new_graph.capture_begin()
            buf.copy_(torch.randn_like(buf))
            new_graph.capture_end()

        torch.npu.current_stream().wait_stream(stream)
        buf.zero_()
        new_graph.replay()
        torch.npu.synchronize()

        self.assertTrue(bool((buf.cpu() != 0).any()))


if __name__ == "__main__":
    run_tests()
