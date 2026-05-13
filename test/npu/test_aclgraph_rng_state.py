import torch
import torch.nn.functional as F
import torch_npu
import torch_npu.utils._inductor  # noqa: F401
from torch._prims.rng_prims import graphsafe_run_with_rng_state

from torch_npu.testing.common_utils import SupportedDevices
from torch_npu.testing.testcase import TestCase, run_tests


class TestAclgraphRngState(TestCase):
    def _assert_graph_replay_matches_eager(self, op, seed=123):
        torch_npu.npu.manual_seed(seed)
        eager_out = op()
        eager_next = torch.rand(8, device="npu")

        torch_npu.npu.manual_seed(seed)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            graph_out = op()

        torch_npu.npu.manual_seed(seed)
        graph.replay()
        torch.npu.synchronize()
        graph_next = torch.rand(8, device="npu")

        self.assertEqual(graph_out, eager_out)
        self.assertEqual(graph_next, eager_next)

    def _random_op_cases(self):
        x = torch.arange(24, device="npu", dtype=torch.float32).reshape(4, 6) / 10
        probs = torch.tensor(
            [[0.1, 0.2, 0.3, 0.4], [0.4, 0.3, 0.2, 0.1]],
            device="npu",
            dtype=torch.float32,
        )

        return (
            ("rand", lambda: torch.rand((4, 6), device="npu")),
            ("rand_like", lambda: torch.rand_like(x)),
            ("dropout", lambda: F.dropout(x, p=0.35, training=True)),
            ("native_dropout", lambda: torch.native_dropout(x, 0.35, True)),
            ("normal", lambda: torch.empty((4, 6), device="npu").normal_(0.25, 1.5)),
            ("uniform", lambda: torch.empty((4, 6), device="npu").uniform_(-1.0, 1.0)),
            ("multinomial", lambda: torch.multinomial(probs, 3, replacement=True)),
        )

    @SupportedDevices(["Ascend910B", "Ascend910_93"])
    def test_random_ops_capture_replay_match_eager(self):
        torch.npu.set_device(0)

        for name, op in self._random_op_cases():
            with self.subTest(op=name):
                self._assert_graph_replay_matches_eager(op, seed=2024)

    @SupportedDevices(["Ascend910B", "Ascend910_93"])
    def test_get_set_rng_state_during_capture(self):
        torch.npu.set_device(0)

        torch_npu.npu.manual_seed(123)
        eager_state = torch_npu.npu.get_rng_state()
        eager_first = torch.rand(8, device="npu")
        torch_npu.npu.set_rng_state(eager_state)
        eager_second = torch.rand(8, device="npu")
        eager_next = torch.rand(8, device="npu")

        torch_npu.npu.manual_seed(123)
        g = torch.npu.NPUGraph()
        with torch.npu.graph(g):
            graph_state = torch_npu.npu.get_rng_state()
            graph_first = torch.rand(8, device="npu")
            torch_npu.npu.set_rng_state(graph_state)
            graph_second = torch.rand(8, device="npu")

        torch_npu.npu.manual_seed(123)
        g.replay()
        torch.npu.synchronize()
        graph_next = torch.rand(8, device="npu")

        self.assertEqual(eager_first, eager_second)
        self.assertEqual(graph_first, graph_second)
        self.assertEqual(graph_first, eager_first)
        self.assertEqual(graph_next, eager_next)

    @SupportedDevices(["Ascend910B", "Ascend910_93"])
    def test_set_rng_state_with_nonzero_offset_during_capture(self):
        torch.npu.set_device(0)

        torch_npu.npu.manual_seed(123)
        eager_pre = torch.rand(8, device="npu")
        eager_state = torch_npu.npu.get_rng_state()
        eager_first = torch.rand(8, device="npu")
        torch_npu.npu.set_rng_state(eager_state)
        eager_second = torch.rand(8, device="npu")
        eager_next = torch.rand(8, device="npu")

        torch_npu.npu.manual_seed(123)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            graph_pre = torch.rand(8, device="npu")
            graph_state = torch_npu.npu.get_rng_state()
            graph_first = torch.rand(8, device="npu")
            torch_npu.npu.set_rng_state(graph_state)
            graph_second = torch.rand(8, device="npu")

        torch_npu.npu.manual_seed(123)
        graph.replay()
        torch.npu.synchronize()
        graph_next = torch.rand(8, device="npu")

        self.assertEqual(graph_pre, eager_pre)
        self.assertEqual(eager_first, eager_second)
        self.assertEqual(graph_first, graph_second)
        self.assertEqual(graph_first, eager_first)
        self.assertEqual(graph_next, eager_next)

    @SupportedDevices(["Ascend910B", "Ascend910_93"])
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

        graph = torch.npu.NPUGraph()
        default_generator = torch.npu.default_generators[0]
        default_generator_state = create_states(default_generator)
        register_states_to_graph(default_generator_state, graph)

        with torch.npu.graph(graph):
            graphed_random_values = perform_random_generation_steps(
                default_generator_state
            )

        for _ in range(3):
            random_values = perform_random_generation_steps(generator_state)
            graph.replay()
            torch.npu.synchronize()

            self.assertEqual(
                get_final_offsets_of_states(generator_state),
                get_final_offsets_of_states(default_generator_state),
            )
            self.assertEqual(random_values, graphed_random_values)

    @SupportedDevices(["Ascend910B", "Ascend910_93"])
    def test_graphsafe_run_with_rng_state_during_capture(self):
        torch.npu.set_device(0)

        generator = torch.npu.default_generators[0]
        generator.manual_seed(0)
        rng_state = generator.clone_state()
        like = torch.empty(8, device="npu")

        graph = torch.npu.NPUGraph()
        graph.register_generator_state(rng_state)
        with torch.npu.graph(graph):
            graph_out = graphsafe_run_with_rng_state(
                torch.ops.aten.rand_like.default,
                like,
                rng_state=rng_state,
            )

        generator.manual_seed(0)
        eager_ref = torch.rand_like(like)

        generator.manual_seed(0)
        graph.replay()
        torch.npu.synchronize()

        self.assertEqual(graph_out, eager_ref)

    @SupportedDevices(["Ascend910B", "Ascend910_93"])
    def test_graphsafe_run_with_rng_state_backend_select_device_kwarg(self):
        torch.npu.set_device(0)

        generator = torch.npu.default_generators[0]
        generator.manual_seed(0)
        rng_state = generator.clone_state()

        graph = torch.npu.NPUGraph()
        graph.register_generator_state(rng_state)
        with torch.npu.graph(graph):
            graph_out = graphsafe_run_with_rng_state(
                torch.ops.aten.rand.default,
                [8],
                device="npu",
                rng_state=rng_state,
            )

        generator.manual_seed(0)
        eager_ref = torch.rand(8, device="npu")

        generator.manual_seed(0)
        graph.replay()
        torch.npu.synchronize()

        self.assertEqual(graph_out, eager_ref)

    @SupportedDevices(["Ascend910B", "Ascend910_93"])
    def test_register_generator_state_under_inference_mode(self):
        torch.npu.set_device(0)

        generator = torch.npu.default_generators[0]
        generator.manual_seed(0)
        rng_state = generator.clone_state()
        like = torch.empty(8, device="npu")

        graph = torch.npu.NPUGraph()
        with torch.inference_mode():
            graph.register_generator_state(rng_state)

        with torch.npu.graph(graph):
            graph_out = graphsafe_run_with_rng_state(
                torch.ops.aten.rand_like.default,
                like,
                rng_state=rng_state,
            )

        generator.manual_seed(0)
        eager_ref = torch.rand_like(like)

        generator.manual_seed(0)
        graph.replay()
        torch.npu.synchronize()

        self.assertEqual(graph_out, eager_ref)

    @SupportedDevices(["Ascend910B", "Ascend910_93"])
    def test_graph_set_rng_state_seed_mismatch_raises(self):
        torch.npu.set_device(0)

        torch_npu.npu.manual_seed(0)
        torch.rand(1, device="npu")
        torch_npu.npu.manual_seed(1)
        mismatched_state = torch_npu.npu.get_rng_state()
        torch_npu.npu.manual_seed(0)

        graph = torch.npu.NPUGraph()
        seed_mismatch_error = (
            "NPUGeneratorImpl::set_current_seed can be called during stream "
            "capture only if new seed is the same as the original seed."
        )
        with self.assertRaisesRegex(
            RuntimeError,
            seed_mismatch_error,
        ):
            with torch.npu.graph(graph):
                torch_npu.npu.set_rng_state(mismatched_state)


if __name__ == "__main__":
    run_tests()
