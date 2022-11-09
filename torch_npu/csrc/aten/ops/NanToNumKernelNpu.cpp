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

#include <limits>
#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu {
namespace native {
at::Tensor& nan_to_num_out_npu_nocheck(
    const at::Tensor& self,
    c10::optional<double> nan,
    c10::optional<double> posinf,
    c10::optional<double> neginf,
    at::Tensor& result) {
  float nan1 = nan.has_value()? nan.value():0.0;
  float posinf1 = posinf.has_value()? posinf.value():std::numeric_limits<float>::max();
  float neginf1 = neginf.has_value()? neginf.value():std::numeric_limits<float>::lowest();
  OpCommand cmd;
  cmd.Name("NanToNum")
      .Input(self)
      .Output(result)
      .Attr("nan", nan1)
      .Attr("posinf", posinf1)
      .Attr("neginf", neginf1)
      .Run();

  return result;
}

at::Tensor& NPUNativeFunctions::nan_to_num_out(
    const at::Tensor& self,
    c10::optional<double> nan,
    c10::optional<double> posinf,
    c10::optional<double> neginf,
    at::Tensor& result) {
  OpPreparation::CheckOut(
      {self},
      result,
      self);
  nan_to_num_out_npu_nocheck(self, nan, posinf, neginf, result);
  return result;
}

at::Tensor NPUNativeFunctions::nan_to_num(
    const at::Tensor& self,
    c10::optional<double> nan,
    c10::optional<double> posinf,
    c10::optional<double> neginf) {
  at::Tensor result =  OpPreparation::ApplyTensor(self);
  nan_to_num_out_npu_nocheck(self, nan, posinf, neginf, result);
  return result;
}

at::Tensor& NPUNativeFunctions::nan_to_num_(
    at::Tensor& self,
    c10::optional<double> nan,
    c10::optional<double> posinf,
    c10::optional<double> neginf) {
  if (!NpuUtils::check_match(&self)) {
    at::Tensor contiguousSelf = NpuUtils::format_contiguous(self);
    at::Tensor result = nan_to_num_out_npu_nocheck(contiguousSelf, nan, posinf, neginf, contiguousSelf);
    NpuUtils::format_fresh_view(self, result);
  } else {
    nan_to_num_out_npu_nocheck(self, nan, posinf, neginf, self);
  }
  return self;
}

} // namespace native
} // namespace at_npu
