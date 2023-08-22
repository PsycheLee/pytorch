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

#include "torch_npu/csrc/aten/ops/op_api/op_api_common.h"
#include "torch_npu/csrc/framework/utils/KernelNpuOutputSize.h"
#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/framework/utils/OpPreparation.h"
#include "torch_npu/csrc/aten/NPUNativeOpApiFunctions.h"

namespace at_npu {
namespace native {
at::Tensor& NPUNativeOpApiFunctions::_add_relu_out(const at::Tensor& self, const at::Tensor& other,
                                              const at::Scalar& alpha, at::Tensor& result) {
  DO_COMPATIBILITY(aclnnAddReluTensor, NPUNativeFunctions::_add_relu_out(self, other, alpha, result));
  EXEC_NPU_CMD(aclnnAddReluTensor, self, other, alpha, result);
  return result;
}

at::Tensor NPUNativeOpApiFunctions::_add_relu(const at::Tensor& self, const at::Tensor& other, const at::Scalar& alpha) {
  DO_COMPATIBILITY(aclnnAddReluTensor, NPUNativeFunctions::_add_relu(self, other, alpha));
  auto output_size = broadcast_ops_npu_output_size(self, other);
  at::ScalarType result_type = at::native::result_type(self, other);
  at::Tensor result =
      OpPreparation::ApplyTensorWithoutFormat(output_size, self.options().dtype(result_type));
  // calculate the output result of the NPU
  EXEC_NPU_CMD(aclnnAddReluTensor, self, other, alpha, result);
  return result;
}

at::Tensor& NPUNativeOpApiFunctions::_add_relu_(at::Tensor& self, const at::Tensor& other, const at::Scalar& alpha) {
  DO_COMPATIBILITY(aclnnInplaceAddReluTensor, NPUNativeFunctions::_add_relu_(self, other, alpha));
  OpPreparation::CheckMemory({self, other}, {self});
  EXEC_NPU_CMD(aclnnInplaceAddReluTensor, self, other, alpha);
  return self;
}

}  // namespace native
}  // namespace at_npu
