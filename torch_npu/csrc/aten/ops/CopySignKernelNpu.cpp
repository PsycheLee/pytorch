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
#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu
{
  namespace native
  {

    at::Tensor &copysign_scalar_out_npu(const at::Tensor &self, const at::Scalar other, at::Tensor &result)
    {
      at::Tensor formatCastOfSelf = OpPreparation::CastBackToOriFormat(self);
      auto outputSize = formatCastOfSelf.sizes();
      auto dtype1 = self.scalar_type();
      auto outtype = at::ScalarType::Float;
      if (dtype1 == at::ScalarType::Double)
      {
        outtype = at::ScalarType::Double;
      }
      else if (dtype1 == at::ScalarType::Float)
      {
        outtype = at::ScalarType::Float;
      }
      else if (dtype1 == at::ScalarType::Half)
      {
        outtype = at::ScalarType::Half;
      }
      OpPreparation::CheckOut(
          {self},
          result,
          CalcuOpUtil::get_tensor_npu_format(self),
          outtype,
          outputSize);

      OpCommand cmd;
      cmd.Name("Copysign")
          .Input(self)
          .Input(other, self.scalar_type())
          .Output(result)
          .Run();
      return result;
    }

    at::Tensor &copysign_out_npu_nocheck(const at::Tensor &self, const at::Tensor &other, at::Tensor &result)
    {
      // executing the NPU operator
      if (other.dim() == 0)
      {
        copysign_scalar_out_npu(self, other.item(), result);
      }
      OpCommand cmd;
      cmd.Name("Copysign")
          .Input(self)
          .Input(other)
          .Output(result)
          .Run();
      return result;
    }

    at::Tensor &NPUNativeFunctions::copysign_out(const at::Tensor &self_ex, const at::Tensor &other_ex, at::Tensor &result)
    {
      // calculate the output size
      at::Tensor self = self_ex;
      at::Tensor other = other_ex;
      auto outputSize = broadcast_ops_npu_output_size(self, other);
      auto dtype1 = self.scalar_type();
      auto dtype2 = other.scalar_type();
      auto outtype = at::ScalarType::Float;
      if (dtype1 == at::ScalarType::Double || dtype2 == at::ScalarType::Double)
      {
        outtype = at::ScalarType::Double;
      }
      else if (dtype1 == at::ScalarType::Float || dtype2 == at::ScalarType::Float)
      {
        outtype = at::ScalarType::Float;
      }
      else if (dtype1 == at::ScalarType::Half || dtype2 == at::ScalarType::Half)
      {
        outtype = at::ScalarType::Half;
      }
      if (self.scalar_type() != outtype)
      {
        self = NPUNativeFunctions::npu_dtype_cast(self, outtype);
      }
      if (other.scalar_type() != outtype)
      {
        other = NPUNativeFunctions::npu_dtype_cast(other, outtype);
      }
      OpPreparation::CheckOut(
          {self, other},
          result,
          CalcuOpUtil::get_tensor_npu_format(self),
          outtype,
          outputSize);
      copysign_out_npu_nocheck(self, other, result);

      return result;
    }

    at::Tensor NPUNativeFunctions::copysign(const at::Tensor &self_ex, const at::Tensor &other_ex)
    {
      at::Tensor self = self_ex;
      at::Tensor other = other_ex;
      // calculate the output size
      bool isSelfWrapped = CalcuOpUtil::is_scalar_wrapped_to_tensor(self);
      at::Tensor outputTensor = isSelfWrapped ? other : self;

      auto outputSize = broadcast_ops_npu_output_size(self, other);
      auto dtype1 = self.scalar_type();
      auto dtype2 = other.scalar_type();
      auto outtype = at::ScalarType::Float;
      if (dtype1 == at::ScalarType::Double || dtype2 == at::ScalarType::Double)
      {
        outtype = at::ScalarType::Double;
      }
      else if (dtype1 == at::ScalarType::Float || dtype2 == at::ScalarType::Float)
      {
        outtype = at::ScalarType::Float;
      }
      else if (dtype1 == at::ScalarType::Half || dtype2 == at::ScalarType::Half)
      {
        outtype = at::ScalarType::Half;
      }
      if (self.scalar_type() != outtype)
      {
        self = NPUNativeFunctions::npu_dtype_cast(self, outtype);
      }
      if (other.scalar_type() != outtype)
      {
        other = NPUNativeFunctions::npu_dtype_cast(other, outtype);
      }

      // construct the output tensor of the NPU
      at::Tensor result = OpPreparation::ApplyTensorWithFormat(
          outputSize,
          outputTensor.options().dtype(outtype),
          CalcuOpUtil::get_tensor_npu_format(outputTensor));

      // calculate the output result of the NPU
      copysign_out_npu_nocheck(self, other, result);

      return result;
    }

    at::Tensor NPUNativeFunctions::copysign(const at::Tensor &self_ex, at::Scalar other)
    {
      at::Tensor self = self_ex;

      // calculate the output size
      auto outputSize = input_same_output_size(self);
      auto dtype1 = self.scalar_type();
      auto outtype = at::ScalarType::Float;
      if (dtype1 == at::ScalarType::Double)
      {
        outtype = at::ScalarType::Double;
      }
      else if (dtype1 == at::ScalarType::Float)
      {
        outtype = at::ScalarType::Float;
      }
      else if (dtype1 == at::ScalarType::Half)
      {
        outtype = at::ScalarType::Half;
      }

      if (self.scalar_type() != outtype)
      {
        self = NPUNativeFunctions::npu_dtype_cast(self, outtype);
      }
      // construct the output tensor of the NPU
      at::Tensor result = OpPreparation::ApplyTensorWithFormat(
          outputSize,
          self.options().dtype(outtype),
          CalcuOpUtil::get_tensor_npu_format(self));

      // calculate the output result of the NPU
      copysign_scalar_out_npu(self, other, result);

      return result;
    }

    at::Tensor &NPUNativeFunctions::copysign_(at::Tensor &self, const at::Tensor &other_ex)
    {
      at::Tensor other = other_ex;
      auto dtype1 = self.scalar_type();
      auto dtype2 = other.scalar_type();
      auto outtype = at::ScalarType::Float;
      if (dtype1 == at::ScalarType::Double || dtype2 == at::ScalarType::Double)
      {
        outtype = at::ScalarType::Double;
      }
      else if (dtype1 == at::ScalarType::Float || dtype2 == at::ScalarType::Float)
      {
        outtype = at::ScalarType::Float;
      }
      else if (dtype1 == at::ScalarType::Half || dtype2 == at::ScalarType::Half)
      {
        outtype = at::ScalarType::Half;
      }
      if (dtype1 != at::ScalarType::Half && dtype1 != at::ScalarType::Float && dtype1 != at::ScalarType::Double)
      {
        AT_ERROR("result type ", toString(outtype), " can't be cast to the desired output type ", toString(dtype1), ".");
      }
      if (dtype1 != dtype2)
      {
        other = NPUNativeFunctions::npu_dtype_cast(other, dtype1);
      }
      c10::SmallVector<at::Tensor, N> inputs = {self, other};
      c10::SmallVector<at::Tensor, N> outputs = {self};
      CalcuOpUtil::check_memory_over_laps(inputs, outputs);

      if (!NpuUtils::check_match(&self))
      {
        at::Tensor contiguousSelf = NpuUtils::format_contiguous(self);
        at::Tensor result = copysign_out_npu_nocheck(contiguousSelf, other, contiguousSelf);
        NpuUtils::format_fresh_view(self, result);
      }
      else
      {
        copysign_out_npu_nocheck(self, other, self);
      }

      return self;
    }

    at::Tensor &NPUNativeFunctions::copysign_(at::Tensor &self, at::Scalar other)
    {

      auto dtype1 = self.scalar_type();
      auto dtype2 = other.type();
      auto outtype = at::ScalarType::Float;
      if (dtype1 == at::ScalarType::Double || dtype2 == at::ScalarType::Double)
      {
        outtype = at::ScalarType::Double;
      }
      else if (dtype1 == at::ScalarType::Float || dtype2 == at::ScalarType::Float)
      {
        outtype = at::ScalarType::Float;
      }
      else if (dtype1 == at::ScalarType::Half || dtype2 == at::ScalarType::Half)
      {
        outtype = at::ScalarType::Half;
      }
      if (dtype1 != at::ScalarType::Half && dtype1 != at::ScalarType::Float && dtype1 != at::ScalarType::Double)
      {
        AT_ERROR("result type ", toString(outtype), " can't be cast to the desired output type ", toString(dtype1), ".");
      }
      if (!NpuUtils::check_match(&self))
      {
        at::Tensor contiguousSelf = NpuUtils::format_contiguous(self);

        copysign_scalar_out_npu(contiguousSelf, other, contiguousSelf);

        NpuUtils::format_fresh_view(self, contiguousSelf);
      }
      else
      {
        copysign_scalar_out_npu(self, other, self);
      }
      return self;
    }
  } // namespace native
} // namespace at_npu
