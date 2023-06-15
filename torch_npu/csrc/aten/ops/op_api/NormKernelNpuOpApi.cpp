// Copyright (c) 2020 Huawei Technologies Co., Ltd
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
#include "torch_npu/csrc/aten/ops/op_api/op_api_common.h"
#include "torch_npu/csrc/framework/utils/KernelNpuOutputSize.h"
#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/framework/utils/OpPreparation.h"
#include "torch_npu/csrc/aten/NPUNativeOpApiFunctions.h"


namespace at_npu {
namespace native {

int64_t calculate_pval(c10::optional<at::Scalar> p) {
  if (p.has_value()) {
    float val = CalcuOpUtil::GetScalarFloatValue(p.value());
    if (val == INFINITY) {
      return static_cast<int64_t>(INT_MAX); // p = inf
    } else if (val == -INFINITY) {
      return static_cast<int64_t>(INT_MIN); // p = -inf
    } else {
      return static_cast<int64_t>(val);
    }
  } else {
    return static_cast<int64_t>(2); // default: p = 2
  }
}

// norm.out
at::Tensor &NPUNativeOpApiFunctions::norm_out(
    const at::Tensor &self,
    const c10::optional<at::Scalar>& p,
    at::IntArrayRef dim,
    bool keepdim,
    at::Tensor &out) {
  DO_COMPATIBILITY(aclnnNorm, NPUNativeFunctions::norm_out(self, p, dim, keepdim, out));
  auto outputSize = reduce_ops_npu_output_size(self, dim, keepdim);
  OpPreparation::CheckOut(
      {self},
      out,
      ACL_FORMAT_ND,
      self.scalar_type(),
      outputSize);

  if (outputSize.empty()){
    outputSize.push_back(1);
  }
  at::Tensor result = OpPreparation::ApplyTensorWithSizes(outputSize, self.options());
  
  auto pvalue = calculate_pval(p);
  EXEC_NPU_CMD(aclnnNorm, self, pvalue, dim, keepdim, result);
  out = out.copy_(result);
  return out;
}

} // namespace native
} // namespace at_npu