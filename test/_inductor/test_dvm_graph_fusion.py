from unittest import skip
import torch
from torch.fx import Graph, GraphModule
from torch._subclasses.fake_tensor import FakeTensorMode

from torch.testing._internal.common_utils import TestCase
from torch.testing._internal.common_utils import (
    run_tests,
    parametrize,
    instantiate_parametrized_tests,
)
from torch_npu._inductor.dvm.graph_fusion import DvmGraphFusionPatch
from torch_npu._inductor.dvm.fx_pass import decompose_k1_matmul_to_mul


class TestModule(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, a, b, c):
        add = a + b
        mul = add * c
        return torch.sum(mul, dim=(0,), keepdim=True) + 1


class MatMulModule(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, a, b):
        mm = torch.mm(a.t(), b)
        mm = mm.to(torch.float32)
        return mm + 1


class K1MatMulModule(torch.nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

    def forward(self, a, b):
        return torch.mm(a, b) + 1


class TestDvmByGraphFusion(TestCase):
    def _build_fake_bmm_graph(self, lhs, rhs):
        fake_mode = FakeTensorMode(allow_non_fake_inputs=True)
        fake_lhs = fake_mode.from_tensor(lhs)
        fake_rhs = fake_mode.from_tensor(rhs)
        fake_out = fake_mode.from_tensor(torch.bmm(lhs, rhs))

        graph = Graph()
        lhs_node = graph.placeholder("lhs")
        rhs_node = graph.placeholder("rhs")
        lhs_node.meta["val"] = fake_lhs
        rhs_node.meta["val"] = fake_rhs

        bmm_node = graph.call_function(torch.ops.aten.bmm.default, args=(lhs_node, rhs_node))
        bmm_node.meta["val"] = fake_out
        graph.output(bmm_node)
        return GraphModule(torch.nn.Module(), graph)

    @parametrize("dtype", [torch.float16, torch.float32, torch.bfloat16])
    @parametrize("is_dynamic", [True, False])
    def test_basic_partitioning(self, dtype, is_dynamic):
        a = torch.normal(0, 0.1, size=(512, 1024), dtype=dtype).npu()
        b = torch.normal(0, 0.1, size=(512, 1024), dtype=torch.float16).npu()
        c = torch.normal(0, 0.1, size=(1, 1024), dtype=dtype).npu()
        model = TestModule()

        with DvmGraphFusionPatch():
            dvm_compiled_model = torch.compile(
                model, backend="inductor", dynamic=is_dynamic
            )
            with torch.no_grad():
                expect = model(a, b, c)
                result = dvm_compiled_model(a, b, c)
                self.assertEqual(expect, result, atol=1e-3, rtol=1e-3)

    @parametrize("dtype", [torch.float16])
    @parametrize("is_dynamic", [False])
    def test_basic_partitioning_npugraph(self, dtype, is_dynamic):
        a = torch.normal(0, 0.1, size=(512, 1024), dtype=dtype).npu()
        b = torch.normal(0, 0.1, size=(512, 1024), dtype=torch.float16).npu()
        c = torch.normal(0, 0.1, size=(1, 1024), dtype=dtype).npu()
        model = TestModule()
        with DvmGraphFusionPatch():
            dvm_compiled_model = torch.compile(
                model,
                backend="inductor",
                dynamic=is_dynamic,
                options={"triton.cudagraphs": True},
            )
            with torch.no_grad():
                expect = model(a, b, c)
                result = dvm_compiled_model(a, b, c)
                result = dvm_compiled_model(a, b, c)
                self.assertEqual(expect, result, atol=1e-3, rtol=1e-3)

    @parametrize("k,n,m", [(1280, 2560, 640), (1024, 1280, 2560)])
    @parametrize("dtype", [torch.float16, torch.bfloat16])
    @parametrize("is_dynamic", [True, False])
    def test_matmul(self, k, n, m, dtype, is_dynamic):
        a = torch.normal(0, 0.02, size=(k, n), dtype=dtype).npu()
        b = torch.normal(0, 0.02, size=(k, m), dtype=dtype).npu()
        model = MatMulModule()

        with DvmGraphFusionPatch():
            dvm_compiled_model = torch.compile(
                model, backend="inductor", dynamic=is_dynamic
            )
            with torch.no_grad():
                expect = model(a, b)
                result = dvm_compiled_model(a, b)
                self.assertEqual(expect, result, atol=2e-3, rtol=2e-3)

    @parametrize("dtype", [torch.float16, torch.bfloat16])
    @parametrize("is_dynamic", [True, False])
    def test_k1_matmul_to_mul(self, dtype, is_dynamic):
        a = torch.normal(0, 0.02, size=(257, 1), dtype=dtype).npu()
        b = torch.normal(0, 0.02, size=(1, 300), dtype=dtype).npu()
        model = K1MatMulModule()

        with DvmGraphFusionPatch():
            dvm_compiled_model = torch.compile(
                model, backend="inductor", dynamic=is_dynamic
            )
            with torch.no_grad():
                expect = model(a, b)
                result = dvm_compiled_model(a, b)
                self.assertEqual(expect, result, atol=2e-3, rtol=2e-3)

    def test_k1_bmm_singleton_transpose_to_mul(self):
        lhs = torch.randn(4096, 1, 1).transpose(-2, -1)
        rhs = torch.randn(4096, 1, 1024)
        gm = self._build_fake_bmm_graph(lhs, rhs)

        gm = decompose_k1_matmul_to_mul(gm)
        targets = [node.target for node in gm.graph.nodes if node.op == "call_function"]

        self.assertIn(torch.ops.aten.mul.Tensor, targets)
        self.assertNotIn(torch.ops.aten.bmm.default, targets)

    def test_k1_bmm_zero_stride_singleton_to_mul(self):
        base = torch.randn(4096)
        lhs = torch.as_strided(base, (4096, 1, 1), (1, 0, 0))
        rhs = torch.randn(4096, 1, 1024)
        gm = self._build_fake_bmm_graph(lhs, rhs)

        gm = decompose_k1_matmul_to_mul(gm)
        targets = [node.target for node in gm.graph.nodes if node.op == "call_function"]

        self.assertIn(torch.ops.aten.mul.Tensor, targets)
        self.assertNotIn(torch.ops.aten.bmm.default, targets)


instantiate_parametrized_tests(TestDvmByGraphFusion)

if __name__ == "__main__":
    run_tests()
