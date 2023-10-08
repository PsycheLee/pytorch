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
// limitations under the License

#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu
{
  namespace native
  {

    at::Tensor &polar_out_npu_nocheck(const at::Tensor &abs, const at::Tensor &angle, at::Tensor &result)
    {
      OpCommand cmd;
      cmd.Name("Polar")
          .Input(abs)
          .Input(angle)
          .Output(result)
          .Run();

      return result;
    }

    at::Tensor &NPUNativeFunctions::polar_out(const at::Tensor &abs, const at::Tensor &angle, at::Tensor &result)
    {
      at::ScalarType absType = abs.scalar_type();
      at::ScalarType outType;
      if (absType == at::ScalarType::Float)
      {
        outType = at::ScalarType::ComplexFloat;
      }
      else if (absType == at::ScalarType::Double)
      {
        outType = at::ScalarType::ComplexDouble;
      }
      OpPreparation::CheckOut(
          {abs, angle},
          result,
          CalcuOpUtil::get_tensor_npu_format(abs),
          outType,
          abs.sizes());
      polar_out_npu_nocheck(abs, angle, result);

      return result;
    }

    at::Tensor NPUNativeFunctions::polar(const at::Tensor &abs, const at::Tensor &angle)
    {
      at::TensorOptions option = abs.options();
      at::ScalarType absType = abs.scalar_type();
      at::ScalarType outType;
      if (absType == at::ScalarType::Float)
      {
        outType = at::ScalarType::ComplexFloat;
      }
      else
      {
        if (absType == at::ScalarType::Double)
        {
          outType = at::ScalarType::ComplexDouble;
        }
      }
      option = option.dtype(outType);
      at::Tensor result = OpPreparation::ApplyTensor(abs, option);
      polar_out_npu_nocheck(abs, angle, result);

      return result;
    }

  } // namespace native
} // namespace at_npu
