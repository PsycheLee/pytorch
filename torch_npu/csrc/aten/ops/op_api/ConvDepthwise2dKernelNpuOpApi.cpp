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

#include <ATen/Tensor.h>
#include <c10/util/SmallVector.h>

#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/aten/NPUNativeOpApiFunctions.h"
#include "torch_npu/csrc/aten/ops/op_api/op_api_common.h"
#include "torch_npu/csrc/framework/utils/KernelNpuOutputSize.h"

namespace at_npu {
namespace native {

const at::Tensor NPUNativeOpApiFunctions::_conv_depthwise2d_out(
    const at::Tensor& self,
    const at::Tensor& weight,
    at::IntArrayRef kernel_size,
    const c10::optional<at::Tensor>& bias_opt,
    at::IntArrayRef stride,
    at::IntArrayRef padding,
    at::IntArrayRef dilation,
    const at::Tensor& out) {
  DO_COMPATIBILITY(aclnnConvDepthwise2d, NPUNativeFunctions::_conv_depthwise2d_out(self, weight, kernel_size, bias_opt,
                                                                                   stride, padding, dilation, out));
  const at::Tensor& bias = c10::value_or_else(bias_opt, [] {return at::Tensor();});
  int8_t cube_math_type = CalcuOpUtil::GetCubeMathType(native::env::IsAllowConvHF32);
  EXEC_NPU_CMD(aclnnConvDepthwise2d, self, weight, kernel_size, bias, stride, padding, dilation, out, cube_math_type);
  return out;
}

at::Tensor NPUNativeOpApiFunctions::_conv_depthwise2d(
    const at::Tensor& self,
    const at::Tensor& weight,
    at::IntArrayRef kernel_size,
    const c10::optional<at::Tensor>& bias_opt,
    at::IntArrayRef stride,
    at::IntArrayRef padding,
    at::IntArrayRef dilation) {
  DO_COMPATIBILITY(aclnnConvDepthwise2d, NPUNativeFunctions::_conv_depthwise2d(self, weight, kernel_size, bias_opt,
                                                                               stride, padding, dilation));
  const at::Tensor& bias = c10::value_or_else(bias_opt, [] {return at::Tensor();});
  auto output_size = conv_depthwise2d_npu_output_size(self, weight, kernel_size, stride, padding, dilation);
  at::Tensor out = OpPreparation::ApplyTensorWithoutFormat(self, output_size);
  int8_t cube_math_type = CalcuOpUtil::GetCubeMathType(native::env::IsAllowConvHF32);
  EXEC_NPU_CMD(aclnnConvDepthwise2d, self, weight, kernel_size, bias, stride, padding, dilation, out, cube_math_type);
  return out;
}