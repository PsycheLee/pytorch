// Copyright (c) 2020 Huawei Technologies Co., Ltd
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
#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/aten/NPUNativeOpApiFunctions.h"
#include "torch_npu/csrc/aten/ops/op_api/op_api_common.h"

namespace at_npu {
namespace native {

at::Tensor& NPUNativeOpApiFunctions::std_out(
    const at::Tensor& self, 
    at::IntArrayRef dim, 
    bool unbiased, 
    bool keepdim,
    at::Tensor& result) {
  DO_COMPATIBILITY(aclnnStd, NPUNativeFunctions::std_out(self, dim, unbiased, keepdim, result));
  auto outputSize = reduce_ops_npu_output_size(self, dim, keepdim);
  auto realCorrection = unbiased ? 1 : 0;

  OpPreparation::CheckOut(
      {self}, 
      result, 
      ACL_FORMAT_ND,
      self.scalar_type(),
      outputSize);

  EXEC_NPU_CMD(aclnnStd, self, dim, realCorrection, keepdim, result);
  return result;
}

at::Tensor& NPUNativeOpApiFunctions::std_out(
    const at::Tensor& self,
    c10::optional<at::IntArrayRef> dim,
    c10::optional<int64_t> correction,
    bool keepdim,
    at::Tensor& result) {
  DO_COMPATIBILITY(aclnnStd, NPUNativeFunctions::std_out(self, dim, correction, keepdim, result));
  auto outputSize = reduce_ops_npu_output_size(self, dim, keepdim);
  auto realDim = ConvertType(dim);
  auto realCorrection = correction.has_value() ? correction.value() : 1;

  OpPreparation::CheckOut(
      {self},
      result,
      ACL_FORMAT_ND,
      self.scalar_type(),
      outputSize);

  EXEC_NPU_CMD(aclnnStd, self, realDim, realCorrection, keepdim, result);
  return result;
}

at::Tensor NPUNativeOpApiFunctions::std(
    const at::Tensor & self,
    c10::optional<at::IntArrayRef> dim,
    c10::optional<int64_t> correction,
    bool keepdim) {
  DO_COMPATIBILITY(aclnnStd, NPUNativeFunctions::std_out(self, dim, correction, keepdim));
  auto outputSize = reduce_ops_npu_output_size(self, dim, keepdim);
  auto realDim = ConvertType(dim);
  auto realCorrection = correction.has_value() ? correction.value() : 1;
  at::Tensor result = OpPreparation::ApplyTensor(outputSize, self.options(), self);

  EXEC_NPU_CMD(aclnnStd, self, realDim, realCorrection, keepdim, result);
  return result;
}

} // namespace native
} // namespace at_npu
