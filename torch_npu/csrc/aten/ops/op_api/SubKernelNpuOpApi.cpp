// Copyright (c) 2023 Huawei Technologies Co., Ltd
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
#include "torch_npu/csrc/aten/NPUGeneratorImpl.h"
#include "torch_npu/csrc/aten/NPUNativeOpApiFunctions.h"
#include "torch_npu/csrc/aten/ops/op_api/op_api_common.h"
#include <third_party/acl/inc/acl/op_api/aclnn_op.h>

namespace at_npu {
namespace native {

at::Tensor &sub_out_npu_nocheck(
    const at::Tensor &self,
    const at::Tensor &other,
    const at::Scalar alpha,
    at::Tensor &result) {
  // executing the NPU operator
  if (other.dim() == 0 && !at_npu::key::isDeviceTensor(other)) {
    c10::Scalar others = at_npu::native::CalcuOpUtil::ConvertTensorToScalar(other);
    EXEC_NPU_CMD(aclnnSubs, self, others, alpha, result);
  } else {
    EXEC_NPU_CMD(aclnnSub, self, other, alpha, result);
  }
  return result;
}

static at::Tensor self_tensor_to_device(const at::Tensor &tensor, const at::ScalarType resultType) {
  if (at_npu::native::CalcuOpUtil::IsScalarWrappedToTensor(tensor)) {
    at::Scalar scalar = CalcuOpUtil::ConvertTensorToScalar(tensor);
    return CalcuOpUtil::CopyScalarToDevice(scalar, resultType);
  }
  return tensor;
}

at::Tensor &NPUNativeOpApiFunctions::sub_out(
    const at::Tensor &self,
    const at::Tensor &other,
    const at::Scalar &alpha,
    at::Tensor &result) {
  DO_COMPATILIBLITY(aclnnSub, NPUNativeFunctions::sub_out(self, other, alpha, result));
  DO_COMPATILIBLITY(aclnnSubs, NPUNativeFunctions::sub_out(self, other, alpha, result));
  bool isSelfWrapped = CalcuOpUtil::IsScalarWrappedToTensor(self);
  at::Tensor outputTensor = isSelfWrapped ? other : self;
  auto outputSize = broadcast_ops_npu_output_size(self, other);
  at::ScalarType resultType = at::native::result_type(self, other);
  at::Tensor selfConverted = self_tensor_to_device(self, resultType);
  OpPreparation::CheckOut(
      {self},
      result,
      CalcuOpUtil::GetTensorNpuFormat(outputTensor),
      result.scalar_type(),
      outputSize);

  sub_out_npu_nocheck(selfConverted, other, alpha, result);
  return result;
}

at::Tensor NPUNativeOpApiFunctions::sub(const at::Tensor &self, const at::Tensor &other, const at::Scalar &alpha) {
  DO_COMPATILIBLITY(aclnnSub, NPUNativeFunctions::sub(self, other, alpha));
  DO_COMPATILIBLITY(aclnnSubs, NPUNativeFunctions::sub(self, other, alpha));
  auto outSize = broadcast_ops_npu_output_size(self, other);
  at::ScalarType resultType = at::native::result_type(self, other);
  at::Tensor selfConverted = self_tensor_to_device(self, resultType);

  auto result = OpPreparation::ApplyTensorWithFormat(outSize, self.options(), CalcuOpUtil::GetTensorNpuFormat(self));
  sub_out_npu_nocheck(selfConverted, other, alpha, result);
  return result;
}

at::Tensor NPUNativeOpApiFunctions::sub(const at::Tensor &self, const at::Scalar &other, const at::Scalar &alpha) {
  DO_COMPATILIBLITY(aclnnSubs, NPUNativeFunctions::sub(self, other, alpha));
  auto outSize = input_same_output_size(self);
  auto result = OpPreparation::ApplyTensorWithFormat(outSize, self.options(), CalcuOpUtil::GetTensorNpuFormat(self));
  EXEC_NPU_CMD(aclnnSubs, self, other, alpha, result);
  return result;
}

} // namespace native
} // namespace at_npu
