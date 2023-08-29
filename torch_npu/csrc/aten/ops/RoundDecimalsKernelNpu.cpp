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

static void round_decimals_check(const at::Tensor& self, int64_t decimals) {
  if (isIntegralType(self.scalar_type(), true)) {
    TORCH_CHECK(decimals == 0, "round_npu not implemented for ", toString(self.scalar_type()), " with decimals != 0");
  }
}

at::Tensor& round_out_npu_nocheck(const at::Tensor& self, int64_t decimals, at::Tensor& result) {
  OpCommand cmd;
  cmd.Name("Round")
     .Input(self)
     .Output(result)
     .Attr("decimals", decimals)
     .Run();

  return result;
}

at::Tensor& NPUNativeFunctions::round_out(const at::Tensor& self, int64_t decimals, at::Tensor& result) {
  round_decimals_check(self, decimals);
  OpPreparation::CheckOut({self}, result, self);

  if (!NpuUtils::check_match(&result)) {
    at::Tensor contiguous_result = NpuUtils::format_contiguous(result);
    round_out_npu_nocheck(self, decimals, contiguous_result);
    NpuUtils::format_fresh_view(result, contiguous_result);
  } else {
    round_out_npu_nocheck(self, decimals, result);
  }

  return result;
}

at::Tensor NPUNativeFunctions::round(const at::Tensor& self, int64_t decimals) {
  round_decimals_check(self, decimals);
  at::Tensor result = OpPreparation::ApplyTensor(self);
  round_out_npu_nocheck(self, decimals, result);

  return result;
}

at::Tensor& NPUNativeFunctions::round_(at::Tensor& self, int64_t decimals) {
  round_decimals_check(self, decimals);
  NPUNativeFunctions::round_out(self, decimals, self);

  return self;
}
} // namespace native
} // namespace at_npu
