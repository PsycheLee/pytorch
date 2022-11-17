// Copyright (c) 2022 Huawei Technologies Co., Ltd
// Copyright (c) 2022, Facebook CORPORATION.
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

#include "torch_npu/csrc/framework/utils/KernelNpuOutputSize.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"

namespace at_npu {
namespace native {

at::Tensor& log_normal_out_npu(const at::Tensor& self, double mean, double std, c10::optional<at::Generator> gen_,
    at::Tensor& result) {
  OpCommand cmd;
  cmd.Name("LogNormalReverse")
      .Input(self)
      .Output(result)
      .Attr("mean", static_cast<float>(mean))
      .Attr("std", static_cast<float>(std))
      .Run();

  return result;
}

at::Tensor& NPUNativeFunctions::log_normal_(at::Tensor& self, double mean, double std, c10::optional<at::Generator> gen_) {
  // The operator needs to use fp32 for calculation.
  at::Tensor selfCopy = self;
  if (self.scalar_type() == at::ScalarType::Half) {
    selfCopy = NPUNativeFunctions::npu_dtype_cast(selfCopy, at::ScalarType::Float);
  }
  if (!NpuUtils::check_match(&selfCopy)) {
    at::Tensor selfContiguous = NpuUtils::format_contiguous(selfCopy);
    at::Tensor result = log_normal_out_npu(selfContiguous, mean, std, gen_, selfContiguous);
    NpuUtils::format_fresh_view(selfCopy, result);
  } else {
    log_normal_out_npu(selfCopy, mean, std, gen_, selfCopy);
  }
  if (self.scalar_type() == at::kHalf) {
    self.copy_(selfCopy);
  } else {
    self = selfCopy;
  }

  return self;
}
} // namespace native
} // namespace at_npu
