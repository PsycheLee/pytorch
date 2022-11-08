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

namespace at_npu
{
  namespace native
  {
    at::Tensor &logcumsumexp_out_npu_nocheck(const at::Tensor &self, int64_t dim, at::Tensor &result)
    {
      OpCommand cmd;
      at::Scalar dimScalar(dim);
      cmd.Name("CumulativeLogsumexpD")
          .Input(self)
          .Output(result)
          .Attr("axis", dim)
          .Run();

      return result;
    }
    at::Tensor &NPUNativeFunctions::logcumsumexp_out(const at::Tensor &self, int64_t dim, at::Tensor &result)
    {
      // calculate the output size
      auto outputSize = input_same_output_size(self);
      OpPreparation::CheckOut(
          {self},
          result,
          CalcuOpUtil::get_tensor_npu_format(self),
          self.scalar_type(),
          outputSize);
      logcumsumexp_out_npu_nocheck(self, dim, result);

      return result;
    }
    at::Tensor &NPUNativeFunctions::logcumsumexp_out(const at::Tensor &self, at::Dimname dim, at::Tensor &result)
    {
      // calculate the output size
      auto outputSize = input_same_output_size(self);
      OpPreparation::CheckOut(
          {self},
          result,
          CalcuOpUtil::get_tensor_npu_format(self),
          self.scalar_type(),
          outputSize);
      logcumsumexp_out_npu_nocheck(self, dimname_to_position(self, dim), result);

      return result;
    }

    at::Tensor NPUNativeFunctions::logcumsumexp(const at::Tensor &self, int64_t dim)
    {
      auto outputSize = input_same_output_size(self);
      at::Tensor result = OpPreparation::ApplyTensor(self, outputSize);
      logcumsumexp_out_npu_nocheck(self, dim, result);
      return result;
    }
    at::Tensor NPUNativeFunctions::logcumsumexp(const at::Tensor &self, at::Dimname dim)
    {
      auto outputSize = input_same_output_size(self);
      at::Tensor result = OpPreparation::ApplyTensor(self, outputSize);
      logcumsumexp_out_npu_nocheck(self, dimname_to_position(self, dim), result);
      return result;
    }
  } // namespace native
} // namespace at
