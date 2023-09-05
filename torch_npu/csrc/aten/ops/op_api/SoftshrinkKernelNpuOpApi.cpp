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
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/aten/NPUNativeOpApiFunctions.h"
#include "torch_npu/csrc/aten/ops/op_api/op_api_common.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"

namespace at_npu {
namespace native {

at::Tensor NPUNativeOpApiFunctions::softshrink(const at::Tensor& self, const at::Scalar& lambd) {
  DO_COMPATIBILITY(aclnnSoftshrink, NPUNativeFunctions::softshrink(self, lambd));

  TORCH_CHECK(lambd.toFloat() > 0, "lambd should be greater than 0");
  auto output_size = input_same_output_size(self);
  at::Tensor result = OpPreparation::ApplyTensorWithoutFormat(output_size, self.options());

  // calculate the output result of the NPU
  EXEC_NPU_CMD(aclnnSoftshrink, self, lambd, result);
  return result;
}

at::Tensor& NPUNativeOpApiFunctions::softshrink_out(const at::Tensor& self, const at::Scalar& lambd, at::Tensor& result) {
  DO_COMPATIBILITY(aclnnSoftshrink, NPUNativeFunctions::softshrink_out(self, lambd, result));

  TORCH_CHECK(lambd.toFloat() > 0, "lambd should be greater than 0");
  auto output_size = input_same_output_size(self);
  OpPreparation::CheckOut({self}, result, result.scalar_type(), output_size);

  // calculate the output result of the NPU
  EXEC_NPU_CMD(aclnnSoftshrink, self, lambd, result);
  return result;
}

}  // namespace native
}  // namespace at_npu