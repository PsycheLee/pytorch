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
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu {
namespace native {

at::Tensor linear_backward_out_npu(
    at::Tensor& result,
    const at::Tensor& input,
    const at::Tensor& weight,
    bool transpose_x1,
    bool transpose_x2) {
  int64_t offset_x = 0;
  OpCommand cmd;
  cmd.Name("MatMulV2")
      .Input(input)
      .Input(weight)
      .Output(result)
      .Attr("transpose_x1", transpose_x1)
      .Attr("transpose_x2", transpose_x2)
      .Attr("offset_x", offset_x)
      .Run();
  return result;
}

tuple<at::Tensor, at::Tensor> NPUNativeFunctions::npu_linear_backward(
    const at::Tensor& grad,
    const at::Tensor& input,
    const at::Tensor& weight) {
  c10::SmallVector<int64_t, SIZE> inputGradOutputSize = {
      grad.size(0),
      weight.size(1)};
  c10::SmallVector<int64_t, SIZE> weightGradOutputSize = {
      grad.size(1),
      input.size(1)};
  at::Tensor inputGrad = OpPreparation::ApplyTensor(input, inputGradOutputSize);
  at::Tensor weightGrad = OpPreparation::ApplyTensor(weight, weightGradOutputSize);

  if (CalcuOpUtil::get_tensor_npu_format(grad) == CalcuOpUtil::get_tensor_npu_format(weight)) {
    linear_backward_out_npu(inputGrad, grad, weight, false, false);
    linear_backward_out_npu(weightGrad, grad, input, true, false);
  } else {
    at::Tensor gradFormatcast = OpPreparation::ApplyTensor(grad, grad.sizes());
    gradFormatcast = NPUNativeFunctions::npu_format_cast(grad, CalcuOpUtil::get_tensor_npu_format(weight));
    linear_backward_out_npu(inputGrad, gradFormatcast, weight, false, false);
    linear_backward_out_npu(weightGrad, gradFormatcast, input, true, false);
  }

  return std::tie(inputGrad, weightGrad);
}

} // namespace native
} // namespace at_npu