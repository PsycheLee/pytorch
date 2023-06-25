#include <ATen/WrapDimUtilsMulti.h>

#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu {
namespace native {

at::Tensor NPUNativeFunctions::tensordot(
    const at::Tensor& input1,
    const at::Tensor& input2,
    at::IntArrayRef dims1,
    at::IntArrayRef dims2) {
  TORCH_CHECK(dims1.size() == dims2.size(), "both dimension lists should have same length");
  TORCH_CHECK(input1.scalar_type() == input2.scalar_type(), "both inputs should have same dtype");
  int64_t csize = 1;
  at::Tensor t1 = input1;
  at::Tensor t2 = input2;
  for (const auto i : c10::irange(dims1.size())) {
    int s1 = input1.size(dims1[i]);
    int s2 = input2.size(dims2[i]);
    if (s2 == 1) {
      t1 = t1.sum(dims1[i], true);
    } else if (s1 == 1) {
      t2 = t2.sum(dims2[i], true);
    } else {
      TORCH_CHECK(s1 == s2, "contracted dimensions need to match, but first has size ", s1, " in dim ", dims1[i],
          " and second has size ", s2, " in dim ", dims2[i]);
      csize *= s1;
    }
  }

  auto cdims1 = at::dim_list_to_bitset(dims1, input1.dim());
  auto cdims2 = at::dim_list_to_bitset(dims2, input2.dim());
  std::vector<int64_t> p1, p2, rsizes;
  p1.reserve(input1.dim());
  p2.reserve(input2.dim());
  rsizes.reserve(input1.dim() + input2.dim() - (int64_t) dims1.size());
  int64_t size1 = 1;
  int64_t size2 = 1;

  for (const auto i : c10::irange(input1.dim())) {
    if (!cdims1[i]) {
      p1.emplace_back(i);
      size1 *= t1.size(i);
      rsizes.emplace_back(t1.size(i));
    }
  }
  for (const auto x : dims1) {
    p1.emplace_back(x);
  }
  for (const auto x : dims2) {
    p2.emplace_back(x);
  }
  for (const auto i : c10::irange(input2.dim())) {
    if (!cdims2[i]) {
      p2.emplace_back(i);
      size2 *= t2.size(i);
      rsizes.emplace_back(t2.size(i));
    }
  }
  t1 = t1.permute(p1).reshape({size1, csize});
  t2 = t2.permute(p2).reshape({csize, size2});
  return NPUNativeFunctions::matmul(t1, t2).reshape(rsizes);
}

at::Tensor& NPUNativeFunctions::tensordot_out(
    const at::Tensor& input1,
    const at::Tensor& input2,
    at::IntArrayRef dims1,
    at::IntArrayRef dims2,
    at::Tensor& result) {
  at::Tensor result_tmp = NPUNativeFunctions::tensordot(input1, input2, dims1, dims2);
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
