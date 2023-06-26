// Copyright (c) 2023 Huawei Technologies Co., Ltd
// Copyright (c) 2019, Facebook CORPORATION.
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

#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/aten/NPUNativeOpApiFunctions.h"
#include "torch_npu/csrc/aten/ops/op_api/op_api_common.h"

namespace at_npu {
namespace native {

tuple<at::Tensor, at::Tensor, at::Tensor> NPUNativeOpApiFunctions::_unique2(
    const at::Tensor& selfOp,
    bool sorted,
    bool return_inverse,
    bool return_counts) {

    DO_COMPATIBILITY(aclnnUnique2, NPUNativeFunctions::_unique2(selfOp, sorted, return_inverse, return_counts));
  /*
   * 算子去重调用的std::unordered_set会根据hash函数打乱顺序，fp16场景与基本数据类型的打乱方式不同，使得sorted=false时，fp16精度不达标。
   * 此外，算子去重时，fp16存在数据精度损失，因此这里将fp16强转fp32处理
   */
  const at::Tensor self = selfOp.scalar_type() == at::kHalf ? NPUNativeFunctions::npu_dtype_cast(selfOp, at::kFloat) : selfOp;
  
  if (self.numel() == 0) {
    at::Tensor result = OpPreparation::ApplyTensor(self, {0});
    at::Tensor yInverse = OpPreparation::ApplyTensor({0}, self.options().dtype(at::kLong), self);
    at::Tensor yCounts = OpPreparation::ApplyTensor({0}, self.options().dtype(at::kLong), self);
    return std::tie(result, yInverse, yCounts);
  }
  at::Tensor y = OpPreparation::ApplyTensor(self, self.numel());
  at::Tensor yInverse = !(return_counts || return_inverse) ?
      OpPreparation::ApplyTensorWithFormat({1}, self.options().dtype(at::kLong), ACL_FORMAT_ND) :
      OpPreparation::ApplyTensorWithFormat(self.sizes(), self.options().dtype(at::kLong), ACL_FORMAT_ND);
  at::Tensor yCounts = return_counts ?
      OpPreparation::ApplyTensorWithFormat(self.numel(), self.options().dtype(at::kLong), ACL_FORMAT_ND) :
      OpPreparation::ApplyTensorWithFormat({1}, self.options().dtype(at::kLong), ACL_FORMAT_ND);

  EXEC_NPU_CMD(aclnnUnique2, self, sorted, return_inverse, return_counts, y, yInverse, yCounts);

  if (selfOp.scalar_type() == at::kHalf) {
    y = NPUNativeFunctions::npu_dtype_cast(y, at::kHalf);
  }

  return std::tuple<at::Tensor, at::Tensor, at::Tensor>(y, yInverse, yCounts);
}

} // namespace native
} // namespace at_npu
