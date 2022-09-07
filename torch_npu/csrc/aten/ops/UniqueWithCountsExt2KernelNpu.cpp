// Copyright (c) 2022, Huawei Technologies.All rights reserved.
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
std::tuple<at::Tensor&, at::Tensor&, at::Tensor&,at::Tensor&> unique_with_counts_ext2_consecutive_out_npu(
    at::Tensor& output,
    at::Tensor& idx,
    at::Tensor& inverse_indices,
    at::Tensor& counts,
    const at::Tensor& self, 
    at::ScalarType out_idx,
    const bool sorted, 
    const bool return_inverse, 
    c10::optional<int> dim) {
  at::Tensor selfCopy = self;
  // do half check
  if (self.scalar_type() == at::ScalarType::Half) {
    selfCopy = NPUNativeFunctions::npu_dtype_cast(self, at::ScalarType::Float);
    output = NPUNativeFunctions::npu_dtype_cast(output, at::ScalarType::Float);
  }
  OpCommand cmd;
  cmd.Name("UniqueWithCountsExt2")
     .Input(selfCopy)
     .Input(dim)
     .Output(output)
     .Output(idx)
     .Output(inverse_indices)
     .Output(counts)
     .Attr("return_idx", out_idx)
     .Attr("sorted", sorted)
     .Attr("return_inverse", return_inverse)
     .Run();
  if (self.scalar_type() == at::ScalarType::Half) {
    output = NPUNativeFunctions::npu_dtype_cast(output, at::ScalarType::Half);
  }
  return std::tie(output, idx,inverse_indices, counts);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor,at::Tensor> NPUNativeFunctions::unique_WithCountsExt2(
    const at::Tensor& self, 
    const bool sorted, 
    at::ScalarType out_idx,
    const bool return_inverse, 
    c10::optional<int> dim) {
  at::Tensor output = (dim.has_value()) ? 
      OpPreparation::ApplyTensor(self) : OpPreparation::ApplyTensor(self, {self.numel()});
  at::Tensor inverse_indices = (dim.has_value()) ? 
      OpPreparation::ApplyTensorWithFormat(self.size(dim.value()), self.options().dtype(at::kLong), ACL_FORMAT_ND) :
      OpPreparation::ApplyTensorWithFormat(self.sizes(), self.options().dtype(at::kLong), ACL_FORMAT_ND);
  at::Tensor counts = (dim.has_value()) ? 
      OpPreparation::ApplyTensorWithFormat(self.size(dim.value()), self.options().dtype(at::kLong), ACL_FORMAT_ND) :
      OpPreparation::ApplyTensorWithFormat({self.numel()}, self.options().dtype(at::kLong), ACL_FORMAT_ND);
  at::Tensor idx = (dim.has_value()) ? 
      OpPreparation::ApplyTensorWithFormat(self.size(dim.value()), self.options().dtype(at::kLong), ACL_FORMAT_ND) :
      OpPreparation::ApplyTensorWithFormat({self.numel()}, self.options().dtype(at::kLong), ACL_FORMAT_ND);
  int realDim = dim.has_value() ? dim.value() : 0;
  unique_with_counts_ext2_consecutive_out_npu(output, idx,inverse_indices, counts, self, out_idx,sorted,return_inverse,realDim);
  return std::tie(output, idx,inverse_indices, counts);
}
} // namespace native
} // namespace at