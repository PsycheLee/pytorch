import torch
from torch.testing._internal.common_utils import run_tests
from testutils import TestUtils
import torch_npu


class TestDeberta(TestUtils):
    def fused_14_eager(self, mul_6, arg23_1):
        eq_2: "b8[10, 255]" = torch.ops.aten.eq.Scalar(arg23_1, 1)
        npu_dtype_cast_2: "f16[10, 255]" = torch.ops.npu.npu_dtype_cast.default(eq_2, torch.float16)
        unsqueeze_19: "f16[10, 1, 255]" = torch.ops.aten.unsqueeze.default(npu_dtype_cast_2, 1)
        unsqueeze_20: "f16[10, 1, 255, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_19, 3)
        mul_7: "f16[10, 15, 255, 96]" = torch.ops.aten.mul.Tensor(mul_6, unsqueeze_20)
        amax: "f16[10, 15, 96]" = torch.ops.aten.amax.default(mul_7, [2])
        eq_3: "b8[10, 255]" = torch.ops.aten.eq.Scalar(arg23_1, 2)
        npu_dtype_cast_3: "f16[10, 255]" = torch.ops.npu.npu_dtype_cast.default(eq_3, torch.float16)
        unsqueeze_21: "f16[10, 1, 255]" = torch.ops.aten.unsqueeze.default(npu_dtype_cast_3, 1)
        unsqueeze_22: "f16[10, 1, 255, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_21, 3)
        mul_8: "f16[10, 15, 255, 96]" = torch.ops.aten.mul.Tensor(mul_6, unsqueeze_22)
        amax_1: "f16[10, 15, 96]" = torch.ops.aten.amax.default(mul_8, [2])
        eq_4: "b8[10, 255]" = torch.ops.aten.eq.Scalar(arg23_1, 3)
        npu_dtype_cast_4: "f16[10, 255]" = torch.ops.npu.npu_dtype_cast.default(eq_4, torch.float16)
        unsqueeze_23: "f16[10, 1, 255]" = torch.ops.aten.unsqueeze.default(npu_dtype_cast_4, 1)
        unsqueeze_24: "f16[10, 1, 255, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_23, 3)
        mul_9: "f16[10, 15, 255, 96]" = torch.ops.aten.mul.Tensor(mul_6, unsqueeze_24)
        amax_2: "f16[10, 15, 96]" = torch.ops.aten.amax.default(mul_9, [2])
        eq_5: "b8[10, 255]" = torch.ops.aten.eq.Scalar(arg23_1, 4)
        npu_dtype_cast_5: "f16[10, 255]" = torch.ops.npu.npu_dtype_cast.default(eq_5, torch.float16)
        unsqueeze_25: "f16[10, 1, 255]" = torch.ops.aten.unsqueeze.default(npu_dtype_cast_5, 1)
        unsqueeze_26: "f16[10, 1, 255, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_25, 3)
        mul_10: "f16[10, 15, 255, 96]" = torch.ops.aten.mul.Tensor(mul_6, unsqueeze_26)
        amax_3: "f16[10, 15, 96]" = torch.ops.aten.amax.default(mul_10, [2])
        amax_4: "f16[10, 15, 96]" = torch.ops.aten.amax.default(mul_6, [2])
        return amax, amax_1, amax_2, amax_3, amax_4

    def reduction_test(self, mul_6, arg23_1):
        eq_2: "b8[10, 255]" = torch.ops.aten.eq.Scalar(arg23_1, 1)
        npu_dtype_cast_2: "f16[10, 255]" = torch.ops.npu.npu_dtype_cast.default(eq_2, torch.float16)
        unsqueeze_19: "f16[10, 1, 255]" = torch.ops.aten.unsqueeze.default(npu_dtype_cast_2, 1)
        unsqueeze_20: "f16[10, 1, 255, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_19, 3)
        mul_7: "f16[10, 15, 255, 96]" = torch.ops.aten.mul.Tensor(mul_6, unsqueeze_20)
        return torch.amax(mul_7, [2])

    arg23_1 = torch.rand_strided((10, 255), (255, 1), device='npu:0', dtype=torch.float16)
    buf50 = torch.empty_strided((10, 15, 255, 96), (367200, 1, 1440, 15), device='npu', dtype=torch.float16)

    def test_fused_14_eager(self):
        _, _, _, _, r = fused_14_eager(self.buf50, self.arg23_1)
        fused_14_triton = torch.compile(fused_14_eager, backend="inductor")
        _, _, _, _, r1 = fused_14_triton(self.buf50, self.arg23_1)
        self.assertEqual(r, r1)

    def test_reduction(self):
        r = reduction_test(self.buf50, self.arg23_1)
        reduction_triton = torch.compile(reduction_test, backend="inductor")
        r1 = reduction_triton(self.buf50, self.arg23_1)
        self.assertEqual(r, r1)

    def triton_unk_fused_div_mul_sum_14_eager(self, cat, sum_7, cat_1, sum_8):
        view_151: "f16[10, 256, 4, 128]" = torch.ops.aten.view.default(cat_1, [10, 256, 4, 128])
        slice_19: "f16[10, 255, 4, 128]" = torch.ops.aten.slice.Tensor(view_151, 1, 1, 9223372036854775807)
        unsqueeze_6: "f16[10, 1, 255, 4, 128]" = torch.ops.aten.unsqueeze.default(slice_19, 1)
        view_150: "f16[10, 16, 4, 128]" = torch.ops.aten.view.default(cat, [10, 16, 4, 128]);  
        slice_18: "f16[10, 15, 4, 128]" = torch.ops.aten.slice.Tensor(view_150, 1, 1, 9223372036854775807)
        unsqueeze_5: "f16[10, 15, 1, 4, 128]" = torch.ops.aten.unsqueeze.default(slice_18, 2)
        pow_2: "f32[10, 15, 1, 4, 1]" = torch.ops.aten.pow.Tensor_Scalar(sum_7, 0.5) 
        convert_element_type_63: "f16[10, 15, 1, 4, 1]" = torch.ops.prims.convert_element_type.default(pow_2, torch.float16)
        clamp_min_2: "f16[10, 15, 1, 4, 1]" = torch.ops.aten.clamp_min.default(convert_element_type_63, 1e-06)
        expand_13: "f16[10, 15, 1, 4, 128]" = torch.ops.aten.expand.default(clamp_min_2, [10, 15, 1, 4, 128])
        div_6: "f16[10, 15, 1, 4, 128]" = torch.ops.aten.div.Tensor(unsqueeze_5, expand_13)
        pow_4: "f32[10, 1, 255, 4, 1]" = torch.ops.aten.pow.Tensor_Scalar(sum_8, 0.5)
        convert_element_type_65: "f16[10, 1, 255, 4, 1]" = torch.ops.prims.convert_element_type.default(pow_4, torch.float16)
        clamp_min_3: "f16[10, 1, 255, 4, 1]" = torch.ops.aten.clamp_min.default(convert_element_type_65, 1e-06)
        expand_14: "f16[10, 1, 255, 4, 128]" = torch.ops.aten.expand.default(clamp_min_3, [10, 1, 255, 4, 128])
        div_7: "f16[10, 1, 255, 4, 128]" = torch.ops.aten.div.Tensor(unsqueeze_6, expand_14)
        mul_45: "f16[10, 15, 255, 4, 128]" = torch.ops.aten.mul.Tensor(div_6, div_7)
        sum_9: "f16[10, 15, 255, 4]" = torch.ops.aten.sum.dim_IntList(mul_45, [4])
        mul_46: "f16[10, 15, 255, 4]" = torch.ops.aten.mul.Tensor(sum_9, 0.5)
        return mul_46

    def test_reduction(self):
        buf377 = torch.rand_strided((10, 16, 512), (8192, 512, 1), device='npu', dtype=torch.float16)
        buf379 = torch.rand_strided((10, 15, 1, 4, 1), (60, 4, 600, 1, 600), device='npu', dtype=torch.float32)
        buf380 = torch.rand_strided((10, 256, 512), (131072, 512, 1), device='npu', dtype=torch.float16)
        buf382 = torch.rand_strided((10, 1, 255, 4, 1), (1020, 10208, 4, 1, 10208), device='npu', dtype=torch.float32)
        r1 = triton_unk_fused_div_mul_sum_14_eager(buf377, buf379, buf380, buf382)
        compiled_14 = torch.compile(triton_unk_fused_div_mul_sum_14_eager, backend="inductor")
        r = compiled_14(buf377, buf379, buf380, buf382)

        self.assertEqual(r1, r, rtol=1e-3, atol=1e-3)


if __name__ == "__main__":
    run_tests()
