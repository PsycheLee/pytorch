// Copyright (c) 2020, Huawei Technologies.All rights reserved.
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

#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu {
namespace native {

std::tuple<at::Tensor&, at::Tensor&, at::Tensor&> unique_consecutive_out_npu(
    const at::Tensor& self,
    at::Tensor& result,
    at::Tensor& idx,
    at::Tensor& count,
    bool return_idx,
    bool return_counts,
    c10::optional<int64_t> axis) {
  OpCommand cmd;
  cmd.Name("UniqueConsecutive")
     .Input(self)
     .Output(result)
     .Output(idx)
     .Output(count)
     .Attr("return_idx", return_idx)
     .Attr("return_counts", return_counts);
  if (axis.has_value()) {
    cmd.Attr("axis", axis.value());
  } else
  {
    cmd.Attr("axis", (int64_t)1000);
  }
  cmd.Run();

  return std::tuple<at::Tensor&, at::Tensor&, at::Tensor&>(result, idx, count);
}

tuple<at::Tensor, at::Tensor, at::Tensor> NPUNativeFunctions::unique_consecutive(
    const at::Tensor& self,
    bool return_idx,
    bool return_count,
    c10::optional<int64_t> axis) {
  if (self.numel() == 0) {
    at::Tensor result= OpPreparation::ApplyTensor(self, {0});
    at::Tensor idx = OpPreparation::ApplyTensor({0}, self.options().dtype(at::kLong), self);
    at::Tensor count = OpPreparation::ApplyTensor({0}, self.options().dtype(at::kLong), self);
    return std::tie(result, idx, count);
  }
  
  auto yInverseSize = self.sizes();
  auto ysizes = yInverseSize.vec();
  auto outputSizes = tuple<c10::SmallVector<int64_t, SIZE>, c10::SmallVector<int64_t, SIZE>, at::IntArrayRef>(
      {self.numel()}, {1}, yInverseSize);

  at::Tensor selfCopy = self;
  if (self.scalar_type() == at::ScalarType::Half) {
    selfCopy = NPUNativeFunctions::npu_dtype_cast(self, at::ScalarType::Float);
  }
 
  if (!axis.has_value()) {
    at::Tensor result = OpPreparation::ApplyTensor(selfCopy, std::get<0>(outputSizes));
    at::Tensor idx = OpPreparation::ApplyTensorWithFormat(std::get<2>(outputSizes), self.options().dtype(at::kLong), ACL_FORMAT_ND);
    at::Tensor count = OpPreparation::ApplyTensorWithFormat(std::get<0>(outputSizes), self.options().dtype(at::kLong), ACL_FORMAT_ND);
    unique_consecutive_out_npu(selfCopy, result, idx, count, return_idx, return_count, axis);

  if (self.scalar_type() == at::ScalarType::Half) {
    result = NPUNativeFunctions::npu_dtype_cast(result, at::ScalarType::Half);
  }

  if (!return_count) {
    count = at::empty({0}, self.options().dtype(at::kLong));
  }

  if (!(return_count || return_idx)) {
    idx = at::empty({0}, self.options().dtype(at::kLong));
  }
  return std::tuple<at::Tensor, at::Tensor, at::Tensor>(result, idx, count);
  } else {
    at::Tensor result = OpPreparation::ApplyTensor(selfCopy, std::get<2>(outputSizes));
    at::Tensor idx = OpPreparation::ApplyTensorWithFormat({ysizes[axis.value()]}, self.options().dtype(at::kLong), ACL_FORMAT_ND);
    at::Tensor count = OpPreparation::ApplyTensorWithFormat({ysizes[axis.value()]}, self.options().dtype(at::kLong), ACL_FORMAT_ND);
    unique_consecutive_out_npu(selfCopy, result, idx, count, return_idx, return_count, axis);

  if (self.scalar_type() == at::ScalarType::Half) {
    result = NPUNativeFunctions::npu_dtype_cast(result, at::ScalarType::Half);
  }

  if (!return_count) {
    count = at::empty({0}, self.options().dtype(at::kLong));
  } 
  
  if (!(return_count || return_idx)) {
    idx = at::empty({0}, self.options().dtype(at::kLong));
  }
  return std::tuple<at::Tensor, at::Tensor, at::Tensor>(result, idx, count);
  }
  
}

} // namespace native
} // namespace at_npu
