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
#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu
{
  namespace native
  {

    at::Tensor &dvpp_normalize_out(
        const at::Tensor &self,
        const at::Tensor &mean,
        const at::Tensor &std,
        at::Tensor &result)
    {
      OpCommand cmd;
      cmd.Name("Normalize")
          .Input(self)
          .Input(mean)
          .Input(std)
          .Output(result)
          .Run();

      return result;
    }

    at::Tensor NPUNativeFunctions::dvpp_normalize(
        const at::Tensor &self,
        const at::Tensor &mean,
        const at::Tensor &std)
    {
      // calculate the output size
      auto outputSize = input_same_output_size(self);

      // construct the output tensor of the NPU
      at::Tensor result = OpPreparation::ApplyTensor(self, outputSize);

      // calculate the output result of the NPU
      dvpp_normalize_out(self, mean, std, result);

      return result;
    }

    at::Tensor& NPUNativeFunctions::dvpp_normalize_(
        at::Tensor &self,
        const at::Tensor &mean,
        const at::Tensor &std)
    {
      if (!NpuUtils::check_match(&self)) {
        at::Tensor contiguousSelf = NpuUtils::format_contiguous(self);
        at::Tensor result = dvpp_normalize_out(contiguousSelf, mean, std, contiguousSelf);
        NpuUtils::format_fresh_view(self, result);
      } else {
        dvpp_normalize_out(self, mean, std, self);
      }

      return self;
    }

  } // namespace native
} // namespace at_npu