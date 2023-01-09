// Copyright (c) 2022 Huawei Technologies Co., Ltd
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

#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"

namespace at_npu {
namespace native {

at::Tensor &adjust_brightness_nocheck(const at::Tensor &self,
                                      const at::Tensor &factor,
                                      at::Tensor &result) {
  auto images_dims = self.dim();
  TORCH_CHECK(
      images_dims >= 3,
      "the dims of images can only be greater than or equal to 3, but got: ",
      images_dims);
  int64_t npu_format = CalcuOpUtil::get_tensor_npu_format(self);
  TORCH_CHECK(npu_format == ACL_FORMAT_NCHW ,
              "the format of images can only be 'NCHW', but got: ",
              npu_format);
  TORCH_CHECK(self.size(images_dims - 3) == 1 ||
                  self.size(images_dims - 3) == 3,
              "the channel dim value of input0 can only be 1 or 3, but got: ",
              self.size(images_dims - 3));
  TORCH_CHECK(factor.scalar_type() == at::ScalarType::Float,
              "the datatype of factor can only be float32, but got: ",
              factor.scalar_type());
  float factor_value = factor[0].item().toFloat();
  TORCH_CHECK(
      factor_value >= 0,
      "the data value of factor can not be any negative number, but got: ",
      factor_value);
  OpCommand cmd;
  cmd.Name("AdjustBrightnessV2")
      .Input(self)
      .Input(factor)
      .Output(result)
      .Run();
  return result;
}

at::Tensor NPUNativeFunctions::npu_adjust_brightness(const at::Tensor &self,
                                                     const at::Tensor &factor) {
  at::Tensor result = OpPreparation::ApplyTensorWithFormat(
      self, CalcuOpUtil::get_tensor_npu_format(self));
  adjust_brightness_nocheck(self, factor, result);
  return result;
}

} // namespace native
} // namespace at_npu