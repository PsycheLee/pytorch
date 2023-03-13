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

at::Tensor& NPUNativeFunctions::mish_out(const at::Tensor& self, at::Tensor& result) {
  OpPreparation::CheckMemory({self}, {result});
  OpCommand cmd;
  cmd.Name("Mish")
      .Input(self)
      .Output(result)
      .Run();
  return result;
}

at::Tensor NPUNativeFunctions::mish_v2     (const at::Tensor& self) {
  at::Tensor result = OpPreparation::ApplyTensor(self);
  mish_out_v2(self, result);
  return result;
}

at::Tensor& NPUNativeFunctions::mish_v2(at::Tensor& self) {
  if (!NpuUtils::check_match(&self)) {
    at::Tensor contiguousSelf = NpuUtils::format_contiguous(self);
    at::Tensor result = mish_out_v2(contiguousSelf, contiguousSelf);
    NpuUtils::format_fresh_view(self, result);
  } else {
    mish_out_v2(self, self);
  }
  return self;
}

at::Tensor NPUNativeFunctions::mish_backward_out(const at::Tensor& grad_output, const at::Tensor& self, const at::Tensor& grad_input) {
  OpPreparation::CheckMemory({grad_output, self}, {input})
  OpCommand cmd;
  cmd.Name("MishGrad")
      .Input(grad_output)
      .Input(self)
      .Output(grad_input)    
      .Run();
  return result;
}

at::Tensor NPUNativeFunctions::mish_backward(
    const at::Tensor& grad_output,
    const at::Tensor& self) {
  at::Tensor grad_input = OpPreparation::ApplyTensor(self);
  mish_backward_out_v2(grad_output, self, grad_input);
  return grad_input;
}

} // namespace native
} // namespace at_npu