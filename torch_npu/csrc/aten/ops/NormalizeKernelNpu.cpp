// Copyright (c) 2022 Huawei Technologies Co., Ltd
// All rights reserved.
//
// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"

namespace at_npu {
namespace native {

at::Tensor &normalize_out(
    const at::Tensor &self,
    c10::optional<c10::ArrayRef<double>> mean,
    c10::optional<c10::ArrayRef<double>> variance,
    at::ScalarType dtype,
    at::Tensor &result)
{
  auto images_dims = self.dim();
  TORCH_CHECK(mean.has_value() && variance.has_value(),
      "[mean] and [variance] should be mandatory");
  TORCH_CHECK(dtype == at::kFloat || dtype == at::kHalf,
      "The argument 'dtype'  must be torch.float32 or torch.float16");
  TORCH_CHECK(
      images_dims == 3 || images_dims == 4,
      "the dims of images can only be 3 or 4, but got: ",
      images_dims);
  std::vector<int64_t> para_shape = {mean->size()};
  OpCommand cmd;
  cmd.Name("NormalizeV2")
      .Input(self)
      .Input(mean.value(), para_shape, at::kFloat)
      .Input(variance.value(), para_shape, at::kFloat)
      .Output(result)
      .Attr("dtype",dtype)
      .Run();
  return result;
}

at::Tensor NPUNativeFunctions::npu_normalize(
    const at::Tensor &self,
    c10::optional<c10::ArrayRef<double>> mean,
    c10::optional<c10::ArrayRef<double>> variance,
    c10::optional<at::ScalarType> dtype)
{
  at::ScalarType dstType;
  if (dtype.has_value()) {
    dstType = dtype.value();
  } else {
    dstType = at::kFloat;
  }
  // calculate the output size
  auto outputSize = input_same_output_size(self);

  // construct the output tensor of the NPU
  at::Tensor result;
  if (dstType == at::kFloat) { // dtype can only be float or float16
    result = OpPreparation::ApplyTensorWithFormat(
        outputSize,
        self.options().dtype(at::kFloat),
        CalcuOpUtil::GetTensorNpuFormat(self));
  } else {
    result = OpPreparation::ApplyTensorWithFormat(
        outputSize,
        self.options().dtype(at::kHalf),
        CalcuOpUtil::GetTensorNpuFormat(self));
  }

  // calculate the output result of the NPU
  normalize_out(self, mean, variance, dstType, result);

  return result;
}

at::Tensor& NPUNativeFunctions::npu_normalize_(
    at::Tensor &self,
    c10::optional<c10::ArrayRef<double>> mean,
    c10::optional<c10::ArrayRef<double>> variance,
    c10::optional<at::ScalarType> dtype)
{
  at::ScalarType dstType;
  if (dtype.has_value()) {
    dstType = dtype.value();
  } else {
    dstType = at::kFloat;
  }
  TORCH_CHECK(self.scalar_type() == at::kFloat || self.scalar_type() == at::kHalf,
      "inplace image normalize can only support float16 or float32");
  if (!NpuUtils::check_match(&self)) {
    at::Tensor contiguousSelf = NpuUtils::format_contiguous(self);
    at::Tensor result = normalize_out(contiguousSelf, mean, variance, dstType, contiguousSelf);
    NpuUtils::format_fresh_view(self, result);
  } else {
    normalize_out(self, mean, variance, dstType, self);
  }

  return self;
}

} // namespace native
} // namespace at_npu