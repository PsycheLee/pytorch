#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu {
namespace native {

at::Tensor& NPUNativeFunctions::tensordot_out(
    const at::Tensor& input1,
    const at::Tensor& input2,
    at::IntArrayRef dims1,
    at::IntArrayRef dims2,
    at::Tensor& result) {
  at::Tensor result_tmp = at::tensordot(input1, input2, dims1, dims2);
  auto result_dtype = result_tmp.scalar_type();
  auto output_tensor_dtype = result.scalar_type();
  auto output_is_npu = torch_npu::utils::is_npu(result);
  auto input1_is_npu = torch_npu::utils::is_npu(input1);
  auto input2_is_npu = torch_npu::utils::is_npu(input2);
  TORCH_CHECK(
      (output_is_npu && input1_is_npu && input2_is_npu),
      "tensordot: Expected the output and input tensors to be on the "
      "same device, but got the output tensor on ",
      (output_is_npu ? "npu" : "cpu"),
      ", input tensor a on ",
      (input1_is_npu ? "npu" : "cpu"),
      ", and input tensor b on ",
      (input2_is_npu ? "npu!" : "cpu!"));
  TORCH_CHECK(
      result_dtype == output_tensor_dtype,
      "tensordot: Expected the output tensor to have dtype ", result_dtype,
      ", but got an output tensor with dtype ", output_tensor_dtype);
  if (!result.sizes().equals(result_tmp.sizes())) {
    result.resize_as_(result_tmp);
  }
  result.copy_(result_tmp);
  return result;
}

} // namespace native
} // namespace at_npu
