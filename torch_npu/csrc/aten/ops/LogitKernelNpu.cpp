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

at::Tensor& logit_out_npu_nocheck(
    const at::Tensor& self,
    c10::optional<double> eps,
    at::Tensor& result) {
    float eps_ = -1.0;
    if (eps.has_value()) {
      eps_ = (float)eps.value();
    }
    OpCommand cmd;
    cmd.Name("Logit")
      .Input(self)
      .Output(result)
      .Attr("eps", eps_)
      .Run();
    return result;
}

at::Tensor& NPUNativeFunctions::logit_out(
    const at::Tensor& self,
    c10::optional<double> eps,
    at::Tensor& result) {
    OpPreparation::CheckOut(
        {self},
        result,
        self);
    logit_out_npu_nocheck(self, eps, result);
    return result;
}

at::Tensor NPUNativeFunctions::logit(
    const at::Tensor& self,
    c10::optional<double> eps) {
     at::Tensor result =  OpPreparation::ApplyTensor(self);
     logit_out_npu_nocheck(self, eps, result);
     return result;
}

at::Tensor& NPUNativeFunctions::logit_(
    at::Tensor& self,
    c10::optional<double> eps) {
    if (!NpuUtils::check_match(&self)) {
      at::Tensor contiguousSelf = NpuUtils::format_contiguous(self);
      at::Tensor result = logit_out_npu_nocheck(contiguousSelf, eps, contiguousSelf);
      NpuUtils::format_fresh_view(self, result);
    } else {
      logit_out_npu_nocheck(self, eps, self);
    }
    return self;
}

}  // namespace native
}  // namespace at_npu
