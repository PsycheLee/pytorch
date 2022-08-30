// Copyright (c) 2022, Huawei Technologies.All rights reserved.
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

at::Tensor& signbit_out_npu_nocheck(at::Tensor& result, const at::Tensor& self) {
  OpCommand cmd;
  // construct the input2 tensor of the NPU
  //at::Tensor input2 = OpPreparation::ApplyTensor(self);
  //at::Tensor mask = at::zeros({}, input.options().dtype(at::kByte));
  at::Tensor input2 = at::zeros(self.sizes(), self.options());
  //input2 = at::zeros_out(input2,self.sizes());
  cmd.Name("Less")
     .Input(self)
     .Input(input2)
     .Output(result)
     .Run();
  return result;
}

at::Tensor& NPUNativeFunctions::signbit_out(const at::Tensor& self, at::Tensor& result) {
  OpPreparation::CheckOut(
      {self},
      result,
      self);
  signbit_out_npu_nocheck(result, self);
  return result;
}

at::Tensor NPUNativeFunctions::signbit(const at::Tensor& self) {
  // construct the output tensor of the NPU
  auto outputSize = input_same_output_size(self);
  at::Tensor result = OpPreparation::ApplyTensor(outputSize, self.options().dtype(at::kBool), self);
  //at::Tensor result = OpPreparation::ApplyTensor(self);
  // calculate the output result of the NPU
  signbit_out_npu_nocheck(result, self);
  return result;
}


} // namespace native
} // namespace at_npu
