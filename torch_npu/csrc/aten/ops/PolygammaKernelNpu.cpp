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

at::Tensor &polygamma_out_npu_nocheck(int64_t n, const at::Tensor& self, at::Tensor& result) {
  OpCommand cmd;
  cmd.Name("Polygamma")
      .Input(n)
      .Input(self)
      .Output(result)
      .Run();

  return result;
}

at::Tensor &NPUNativeFunctions::polygamma_out(int64_t n, const at::Tensor& self, at::Tensor& result) {
  OpPreparation::CheckOut(
      {self},
      result,
      self);
  polygamma_out_npu_nocheck(n, self, result);

  return result;
}

at::Tensor NPUNativeFunctions::polygamma(int64_t n, const at::Tensor& self) {
  at::Tensor result = OpPreparation::ApplyTensor(self);
  polygamma_out_npu_nocheck(n, self, result);
  return result;
}

at::Tensor &NPUNativeFunctions::polygamma_(at::Tensor& self, int64_t n) {
  if (!NpuUtils::check_match(&self)) {
    at::Tensor contiguousSelf = NpuUtils::format_contiguous(self);
    at::Tensor result =
        polygamma_out_npu_nocheck(n, contiguousSelf, contiguousSelf);
    NpuUtils::format_fresh_view(self, result);
  } else {
    polygamma_out_npu_nocheck(n, self, self);
  }

  return self;
}

}  // namespace native
}  // namespace at_npu
