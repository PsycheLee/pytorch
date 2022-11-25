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

namespace at_npu{
namespace native{

at::Tensor& logit_backward_out_npu_nocheck(
    const at::Tensor& grad_output,
    const at::Tensor& self, 
    c10::optional<double> eps,
    at::Tensor& grad_input) {
    float eps_ = -1.0;
    if (eps.has_value()) {
      eps_ = (float)eps.value();
    }
    OpCommand cmd;
    cmd.Name("LogitGrad")
      .Input(grad_output)
      .Input(self)
      .Output(grad_input)
      .Attr("eps", eps_)
      .Run();
    return grad_input;
}    

at::Tensor& NPUNativeFunctions::logit_backward_out(
    const at::Tensor& grad_output,
    const at::Tensor& self,
    c10::optional<double> eps,
    at::Tensor& grad_input) {
    OpPreparation::CheckOut(
        {grad_output, self}, 
        grad_input,
        self);
    logit_backward_out_npu_nocheck(grad_output, self, eps, grad_input);
    return grad_input;
}

at::Tensor NPUNativeFunctions::logit_backward(
    const at::Tensor& grad_output,
    const at::Tensor& self,
    c10::optional<double> eps) {
     at::Tensor grad_input = OpPreparation::ApplyTensor(self);
     logit_backward_out_npu_nocheck(grad_output, self, eps, grad_input);
     return grad_input;
}

}  // namespace native
}  // namespace at_npu
