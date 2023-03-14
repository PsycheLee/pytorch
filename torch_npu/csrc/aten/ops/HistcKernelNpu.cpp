// Copyright (c) 2023, Huawei Technologies.All rights reserved.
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

    at::Tensor &histc_out_nocheck(
        const at::Tensor &self,
        int64_t bins,
        const at::Scalar &min,
        const at::Scalar &max,
        at::Tensor &result)
    {
      OpPreparation::CheckMemory({self}, {result});
      OpCommand cmd;
      cmd.Name("Histogram")
          .Input(self)
          .Output(result)
          .Attr("bins", (int64_t)bins)
          .Attr("min", min)
          .Attr("max", max)
          .Run();

      return result;
    }

    at::Tensor &NPUNativeFunctions::histc_out(
        const at::Tensor &self,
        int64_t bins,
        const at::Scalar &min,
        const at::Scalar &max,
        at::Tensor &result)
    {
      if (bins <= 0)
      {
        AT_ERROR("bins must be > 0.");
      }
      auto float_min = min.toFloat();
      auto float_max = max.toFloat();
      if (float_min > float_max)
      {
        AT_ERROR("max must be larger than min.");
      }

      c10::SmallVector<int64_t, SIZE> outputSize;
      outputSize = {bins};

      OpPreparation::CheckOut(
          {self},
          result,
          self,
          outputSize);

      OpPipeWithDefinedOut pipe;
      return pipe.CheckMemory({self}, {result})
          .Func([&self, &bins, &min, &max](at::Tensor &result)
                { histc_out_nocheck(self, bins, min, max, result); })
          .Call(result);
      return result;
    }

    at::Tensor NPUNativeFunctions::histc(
        const at::Tensor &self,
        int64_t bins,
        const at::Scalar &min,
        const at::Scalar &max)
    {
      if (bins <= 0)
      {
        AT_ERROR("bins must be > 0.");
      }
      auto float_min = min.toFloat();
      auto float_max = max.toFloat();
      if (float_min > float_max)
      {
        AT_ERROR("max must be larger than min.");
      }
      at::Tensor result = OpPreparation::ApplyTensor(self, {bins});
      histc_out_nocheck(self, bins, min, max, result);
      return result;
    }
  } // namespace native
} // namespace at_npu
