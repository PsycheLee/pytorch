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
#include "torch_npu/csrc/framework/utils/OpAdapter.h"

namespace at_npu {
namespace native {

at::Tensor &digamma_out_npu_nocheck(const at::Tensor& self, at::Tensor& result) {
  OpCommand cmd;
  cmd.Name("Digamma")
      .Input(self)
      .Output(result)
      .Run();

  return result;
}

at::Tensor &NPUNativeFunctions::digamma_out(const at::Tensor& self, at::Tensor& result) {
  OpPreparation::CheckOut(
      {self},
      result,
      self);
  digamma_out_npu_nocheck(self, result);

  return result;
}

at::Tensor NPUNativeFunctions::digamma(const at::Tensor& self) {
  at::Tensor result = OpPreparation::ApplyTensor(self);
  digamma_out_npu_nocheck(self, result);
  return result;
}

at::Tensor &NPUNativeFunctions::digamma_(at::Tensor& self) {
  OpPreparation::CheckMemory({self}, {self});
  if (!NpuUtils::check_match(&self)) {
    at::Tensor contiguousSelf = NpuUtils::format_contiguous(self);
    at::Tensor result = digamma_out_npu_nocheck(contiguousSelf, contiguousSelf);
    NpuUtils::format_fresh_view(self, result);
  } else {
    digamma_out_npu_nocheck(self, self);
  }

  return self;
}

}  // namespace native
}  // namespace at_npu
