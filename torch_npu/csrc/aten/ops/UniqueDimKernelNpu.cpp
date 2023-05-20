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

namespace at_npu
{
  namespace native
  {
    std::tuple<at::Tensor &, at::Tensor &, at::Tensor &, at::Tensor &> unique_dim_out_npu(
        const at::Tensor &self,
        int dim,
        at::Tensor &y,
        at::Tensor &yOutputSize,
        at::Tensor &yInverse,
        at::Tensor &yCounts,
        bool sorted,
        bool return_inverse,
        bool return_counts)
    {
      at::Tensor selfCopy = self;
      // do half check
      if (self.scalar_type() == at::ScalarType::Half) {
        selfCopy = NPUNativeFunctions::npu_dtype_cast(self, at::ScalarType::Float);
        y = NPUNativeFunctions::npu_dtype_cast(y, at::ScalarType::Float);
      }
      int a=0;
      c10::SmallVector<int64_t, N> output_sync_idx = {0, 1, 2, 3};
      OpCommand cmd;
      cmd.Sync(output_sync_idx)
        .Name("UniqueWithCountsExt2")
        .Input(selfCopy)
        .Input(at::Scalar(dim), at::ScalarType::Long)
        .Output(y)
        .Output(yOutputSize)
        .Output(yInverse)
        .Output(yCounts)
        .Attr("sorted", sorted)
        .Attr("return_inverse", return_inverse)
        .Run();
      if (self.scalar_type() == at::ScalarType::Half) {
        y = NPUNativeFunctions::npu_dtype_cast(y, at::ScalarType::Half);
      }
      return std::tie(y, yOutputSize, yInverse, yCounts);
    }

    std::tuple<at::Tensor, at::Tensor, at::Tensor> NPUNativeFunctions::unique_dim(
        const at::Tensor &self,
        int64_t dim,
        bool sorted,
        bool return_inverse,
        bool return_counts)
    {
      at::Tensor y = OpPreparation::ApplyTensor(self);
      at::Tensor yIndice = OpPreparation::ApplyTensorWithFormat(self.size(dim), self.options().dtype(at::kLong), ACL_FORMAT_ND);
      at::Tensor yInverse = OpPreparation::ApplyTensorWithFormat(self.size(dim), self.options().dtype(at::kLong), ACL_FORMAT_ND);
      at::Tensor yCounts = OpPreparation::ApplyTensorWithFormat(self.size(dim), self.options().dtype(at::kLong), ACL_FORMAT_ND);
      unique_dim_out_npu(self, dim, y, yIndice, yInverse, yCounts, sorted, return_inverse, return_counts);
      return std::tie(y, yInverse, yCounts);
    }
  } // namespace native
} // namespace at

