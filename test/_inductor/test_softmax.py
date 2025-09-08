import torch
from torch.testing._internal.common_utils import run_tests
from testutils import TestUtils
import torch_npu

DATA_TYPE = torch.float16


class TestSoftmax(TestUtils):
    def torch_cal(self, view_7, gather, gather_1, arg107_1, full_default):
        slice_3 = torch.ops.aten.slice.Tensor(arg107_1, 1, 0, 256)
        unsqueeze_1 = torch.ops.aten.unsqueeze.default(slice_3, 1)
        unsqueeze_2 = torch.ops.aten.unsqueeze.default(unsqueeze_1, 2)
        expand = torch.ops.aten.expand.default(unsqueeze_2, [11, 1, 256, 256])
        npu_dtype_cast_1 = torch.ops.npu.npu_dtype_cast.default(expand, dtype=DATA_TYPE)

        sub_1 = torch.ops.aten.sub.Tensor(1.0, npu_dtype_cast_1)

        npu_dtype_cast_2 = torch.ops.npu.npu_dtype_cast.default(sub_1, torch.bool)
        where = torch.ops.aten.where.self(npu_dtype_cast_2, full_default, sub_1)

        permute_10 = torch.ops.aten.permute.default(gather_1, [0, 1, 3, 2])
        add_4 = torch.ops.aten.add.Tensor(gather, permute_10)
        mul_4 = torch.ops.aten.mul.Tensor(add_4, 0.07216878364870322)
        add_5 = torch.ops.aten.add.Tensor(view_7, mul_4)
        add_6 = torch.ops.aten.add.Tensor(add_5, where)

        convert_element_type_20 = torch.ops.prims.convert_element_type.default(add_6, torch.float32)
        amax = torch.ops.aten.amax.default(convert_element_type_20, [-1], True)
        sub_4 = torch.ops.aten.sub.Tensor(convert_element_type_20, amax)
        exp = torch.ops.aten.exp.default(sub_4)
        sum_1 = torch.ops.aten.sum.dim_IntList(exp, [-1], True)
        div = torch.ops.aten.div.Tensor(exp, sum_1)
        convert_element_type_21 = torch.ops.prims.convert_element_type.default(div, dtype=DATA_TYPE)
        return convert_element_type_21

    def test_softmax(self):
        buf34 = torch.rand([132, 256, 256], dtype=DATA_TYPE).npu()
        buf47 = torch.rand([11, 12, 256, 256], dtype=DATA_TYPE).npu()
        buf59 = torch.rand([11, 12, 256, 256], dtype=DATA_TYPE).npu()
        arg107_1 = torch.randint(1, 1000, (11, 256), dtype=torch.int64).npu()
        buf61 = torch.full([], -65504.0, dtype=DATA_TYPE).npu()
        view_7 = torch.ops.aten.view.default(buf34, [11, 12, 256, 256]).npu()

        res_ref = self.torch_cal(view_7, buf47, buf59, arg107_1, buf61)

        compiled = torch.compile(self.torch_cal, backend="inductor")
        res1 = compiled(view_7, buf47, buf59, arg107_1, buf61)
        self.assertEqual(res1, res_ref, rtol=1e-2, atol=1e-2)


if __name__ == "__main__":
    run_tests()
