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
from torch_npu._inductor.dvm.graph_build import DvmCodegenInterpreter


aten = torch.ops.aten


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


def make_mm_graph(lhs, rhs, out):
    graph = Graph()
    lhs_node = graph.placeholder("lhs")
    rhs_node = graph.placeholder("rhs")
    mm_node = graph.call_function(aten.mm.default, args=(lhs_node, rhs_node))
    graph.output(mm_node)

    lhs_node.meta["val"] = lhs
    rhs_node.meta["val"] = rhs
    mm_node.meta["val"] = out
    return GraphModule({}, graph)


class TestDvmByGraphFusion(TestCase):
    def test_matmul_contiguous_input_codegen(self):
        with FakeTensorMode():
            lhs = torch.empty_strided(
                (64, 128), (128, 1), device="npu", dtype=torch.float16
            )
            rhs = torch.empty_strided(
                (128, 32), (32, 1), device="npu", dtype=torch.float16
            )
            out = torch.empty_strided(
                (64, 32), (32, 1), device="npu", dtype=torch.float16
            )

        gm = make_mm_graph(lhs, rhs, out)
        codegen = DvmCodegenInterpreter(gm, ktype="split")
        codegen.run()
        src = codegen.code.getvalue()

        self.assertIn("lhs = k.load([64, 128], dvm.float16)", src)
        self.assertNotIn("k.view_load", src)
        self.assertIn("mm_default = k.matmul(lhs, rhs, False, False)", src)
        self.assertEqual(codegen.need_trans_input, [False, False])

    def test_matmul_transpose_view_input_codegen(self):
        with FakeTensorMode():
            lhs = torch.empty_strided(
                (64, 128), (1, 64), device="npu", dtype=torch.float16
            )
            rhs = torch.empty_strided(
                (128, 32), (32, 1), device="npu", dtype=torch.float16
            )
            out = torch.empty_strided(
                (64, 32), (32, 1), device="npu", dtype=torch.float16
            )

        gm = make_mm_graph(lhs, rhs, out)
        codegen = DvmCodegenInterpreter(gm, ktype="split")
        codegen.run()
        src = codegen.code.getvalue()

        self.assertIn("lhs = k.view_load([64, 128], [1, 64], dvm.float16)", src)
        self.assertIn("mm_default = k.matmul(lhs, rhs, False, False)", src)
        self.assertEqual(codegen.need_trans_input, [False, False])

    def test_matmul_unsupported_view_input_codegen_assert(self):
        with FakeTensorMode():
            lhs = torch.empty_strided(
                (64, 128), (256, 2), device="npu", dtype=torch.float16
            )
            rhs = torch.empty_strided(
                (128, 32), (32, 1), device="npu", dtype=torch.float16
            )
            out = torch.empty_strided(
                (64, 32), (32, 1), device="npu", dtype=torch.float16
            )

        gm = make_mm_graph(lhs, rhs, out)
        codegen = DvmCodegenInterpreter(gm, ktype="split")
        with self.assertRaises(AssertionError):
            codegen.run()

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


instantiate_parametrized_tests(TestDvmByGraphFusion)

if __name__ == "__main__":
    run_tests()
