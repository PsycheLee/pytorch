/**
 * Copyright (C)  2022-2022. Huawei Technologies Co., Ltd. All rights reserved.

 * This program is free software; you can redistribute it and/or modify
 * it under the terms of the Apache License Version 2.0.You may not use this file except in compliance with the License.

 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
 * Apache License for more details at
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * @brief
 *
 * @version 1.0
 *
 */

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
    c10::optional<int64_t> dim) {
  at::Tensor selfCopy = self;
  // do half check
  if (self.scalar_type() == at::ScalarType::Half) {
    selfCopy = NPUNativeFunctions::npu_dtype_cast(self, at::ScalarType::Float);
    output = NPUNativeFunctions::npu_dtype_cast(output, at::ScalarType::Float);
  }
  c10::SmallVector<int64_t, N> output_sync_idx = {0, 3};
  OpCommand cmd;
  cmd.Sync(output_sync_idx)
     .Name("UniqueWithCountsExt2")
     .Input(selfCopy);
  if (dim.has_value()) {
    cmd.Input(dim);
  }
     cmd.Output(output)
     .Output(idx)
     .Output(inverse_indices)
     .Output(counts)
     .Attr("return_idx", out_idx)
     .Attr("sorted", sorted)
     .Attr("return_inverse", return_inverse);
  cmd.Run();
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
    c10::optional<int64_t> dim) {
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
  unique_with_counts_ext2_consecutive_out_npu(output, idx,inverse_indices, counts, self, out_idx,sorted,return_inverse, dim);
  return std::tie(output, idx,inverse_indices, counts);
}
} // namespace native
} // namespace at