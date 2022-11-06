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

at::Tensor &lgamma_out_npu_nocheck(const at::Tensor& self, at::Tensor& result) {
  OpCommand cmd;
  cmd.Name("Lgamma")
      .Input(self)
      .Output(result)
      .Run();

  return result;
}

at::Tensor &NPUNativeFunctions::lgamma_out(const at::Tensor& self, at::Tensor& result) {
  at::Tensor input = self;
  if (self.dtype() == at::ScalarType::Int) {
    input = NPUNativeFunctions::npu_dtype_cast(self, at::ScalarType::Float);
  }
  OpPreparation::CheckOut(
      {input},
      result,
      input);
  lgamma_out_npu_nocheck(input, result);

  return result;
}

at::Tensor NPUNativeFunctions::lgamma(const at::Tensor& self) {
  at::Tensor input = self;
  if (self.dtype() == at::ScalarType::Int) {
    input = NPUNativeFunctions::npu_dtype_cast(self, at::ScalarType::Float);
  }
  at::Tensor result = OpPreparation::ApplyTensor(input);
  lgamma_out_npu_nocheck(input, result);
  return result;
}

at::Tensor &NPUNativeFunctions::lgamma_(at::Tensor& self) {
  at::Tensor input = self;
  if (self.dtype() == at::ScalarType::Int) {
    input = NPUNativeFunctions::npu_dtype_cast(self, at::ScalarType::Float);
  }
  if (!NpuUtils::check_match(&input)) {
    at::Tensor contiguousSelf = NpuUtils::format_contiguous(input);
    at::Tensor result = lgamma_out_npu_nocheck(contiguousSelf, contiguousSelf);
    NpuUtils::format_fresh_view(input, result);
  } else {
    lgamma_out_npu_nocheck(input, input);
  }

  if (self.dtype() == at::ScalarType::Int) {
    self.copy_(input);
  } else {
    self = input;
  }
  return self;
}

}  // namespace native
}  // namespace at_npu