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

#include "torch_npu/csrc/framework/utils/KernelNpuOutputSize.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu
{
  namespace native
  {

    // pow.Tensor_Tensor_out
    at::Tensor &pow_tensor_tensor_out_npu_nocheck(const at::Tensor &self, const at::Tensor &exp, at::Tensor &result)
    {
      OpCommand cmd;
      cmd.Name("Pow")
          .Input(self)
          .Input(exp)
          .Output(result)
          .Run();

      return result;
    }

    // pow.Tensor_Scalar_out
    at::Tensor &pow_tensor_scalar_out_npu_nocheck(const at::Tensor &self, at::Scalar exp, at::Tensor &result)
    {
      OpCommand cmd;
      if (exp.toFloat() == 2.0) {
        cmd.Name("Square")
            .Input(self)
            .Output(result)
            .Run();
      } else {
        cmd.Name("Pow")
            .Input(self)
            .Input(exp, self.scalar_type())
            .Output(result)
            .Run();
      }
      return result;
    }

    // pow.Scalar_out
    at::Tensor &pow_scalar_out_npu_nocheck(at::Scalar self, const at::Tensor &exp, at::Tensor &result)
    {
      OpCommand cmd;
      cmd.Name("Pow")
          .Input(self, exp.scalar_type())
          .Input(exp)
          .Output(result)
          .Run();

      return result;
    }

    // pow.Tensor_Tensor_out
    at::Tensor &NPUNativeFunctions::pow_out(const at::Tensor &self, const at::Tensor &exp, at::Tensor &result)
    {
      if (OpPreparation::IsCPUScalar(exp)) {
        return NPUNativeFunctions::pow_out(self, exp.item(), result);
      } else if (OpPreparation::IsCPUScalar(self)) {
        return NPUNativeFunctions::pow_out(self.item(), exp, result);
      } else {
        TORCH_CHECK(self.device() == result.device() && exp.device() == result.device(),
            "Expected all tensors to be on the same device, but found at least two devices, ",
            (self.device().type() == at_npu::key::NativeDeviceType ? "npu" : "cpu"),
            " and ",
            (exp.device().type() == at_npu::key::NativeDeviceType ? "npu! " : "cpu! "));
        auto result_type = at::result_type(self, exp);
        TORCH_CHECK(result.scalar_type() == result_type,
            "result type ", result_type, " can't be cast to the desired output type ",  result.scalar_type());
        at::Tensor self_copy = (self.scalar_type() != result_type) ?
            NPUNativeFunctions::npu_dtype_cast(self, result_type) : self;
        at::Tensor exp_copy = (exp.scalar_type() != result_type) ? 
            NPUNativeFunctions::npu_dtype_cast(exp, result_type) : exp;
        auto output_size = broadcast_ops_npu_output_size(self, exp);
        OpPreparation::CheckOut(
            {self_copy, exp_copy},
            result,
            self_copy,
            output_size);

        OpPipeWithDefinedOut pipe;
        return pipe.CheckMemory({self_copy, exp_copy}, {result})
            .Func([&self_copy, &exp_copy](at::Tensor &result)
            { pow_tensor_tensor_out_npu_nocheck(self_copy, exp_copy, result); })
            .Call(result);
      }
    }

    // pow.Tensor_Scalar_out
    at::Tensor &NPUNativeFunctions::pow_out(const at::Tensor &self, const at::Scalar& exp, at::Tensor &result)
    {
      TORCH_CHECK(self.device() == result.device(),
          "Expected all tensors to be on the same device, but found at least two devices, ",
          (self.device().type() == at_npu::key::NativeDeviceType ? "npu" : "cpu"),
          " and ",
          (result.device().type() == at_npu::key::NativeDeviceType ? "npu! " : "cpu! "));
      auto result_type = at::result_type(self, exp);
      TORCH_CHECK(result.scalar_type() == result_type,
          "result type ", result_type, " can't be cast to the desired output type ",  result.scalar_type());
      at::Tensor self_copy = (self.scalar_type() != result_type) ?
          NPUNativeFunctions::npu_dtype_cast(self, result_type) : self;
      OpPreparation::CheckOut(
          {self_copy},
          result,
          self_copy);

      OpPipeWithDefinedOut pipe;
      return pipe.CheckMemory({self_copy}, {result})
          .Func([&self_copy, &exp](at::Tensor &result)
                { pow_tensor_scalar_out_npu_nocheck(self_copy, exp, result); })
          .Call(result);
    }

    // pow.Scalar_out
    at::Tensor &NPUNativeFunctions::pow_out(const at::Scalar& self, const at::Tensor &exp, at::Tensor &result)
    {
      TORCH_CHECK(exp.device() == result.device(),
          "Expected all tensors to be on the same device, but found at least two devices, ",
          (exp.device().type() == at_npu::key::NativeDeviceType ? "npu" : "cpu"),
          " and ",
          (result.device().type() == at_npu::key::NativeDeviceType ? "npu! " : "cpu! "));
      auto result_type = at::result_type(self, exp);
      TORCH_CHECK(result.scalar_type() == result_type,
          "result type ", result_type, " can't be cast to the desired output type ",  result.scalar_type());
      at::Tensor exp_copy = (exp.scalar_type() != result_type) ?
          NPUNativeFunctions::npu_dtype_cast(exp, result_type) : exp;
      OpPreparation::CheckOut(
          {exp_copy},
          result,
          exp_copy);

      OpPipeWithDefinedOut pipe;
      return pipe.CheckMemory({exp_copy}, {result})
          .Func([&self, &exp_copy](at::Tensor &result)
                { pow_scalar_out_npu_nocheck(self, exp_copy, result); })
          .Call(result);
    }

    at::Tensor NPUNativeFunctions::pow(const at::Tensor &self, const at::Tensor &exp)
    {
      if (OpPreparation::IsCPUScalar(exp)) {
        return NPUNativeFunctions::pow(self, exp.item());
      } else if (OpPreparation::IsCPUScalar(self)) {
        return NPUNativeFunctions::pow(self.item(), exp);
      } else {
        auto result_type = at::result_type(self, exp);
        at::Tensor self_copy = (self.scalar_type() != result_type) ?
            NPUNativeFunctions::npu_dtype_cast(self, result_type) : self;
        at::Tensor exp_copy = (exp.scalar_type() != result_type) ?
            NPUNativeFunctions::npu_dtype_cast(exp, result_type) : exp;
        // calculate the output size
        auto output_size = broadcast_ops_npu_output_size(self_copy, exp_copy);
        at::Tensor result = OpPreparation::ApplyTensor(self_copy, output_size);
        pow_tensor_tensor_out_npu_nocheck(self_copy, exp_copy, result);
        return result;
      }
      
    }

    at::Tensor NPUNativeFunctions::pow(const at::Tensor &self, const at::Scalar& exp)
    {
      auto result_type = at::result_type(self, exp);
      at::Tensor result = OpPreparation::ApplyTensor(self, self.options().dtype(result_type));
      at::Tensor self_copy = (self.scalar_type() != result_type) ? NPUNativeFunctions::npu_dtype_cast(self, result_type) : self;
      pow_tensor_scalar_out_npu_nocheck(self_copy, exp, result);
      return result;
    }

    at::Tensor NPUNativeFunctions::pow(const at::Scalar& self, const at::Tensor &exp)
    {
      auto result_type = at::result_type(exp, self);
      at::Tensor result = OpPreparation::ApplyTensor(exp, exp.options().dtype(result_type));
      at::Tensor exp_copy = (exp.scalar_type() != result_type) ? NPUNativeFunctions::npu_dtype_cast(exp, result_type) : exp;
      pow_scalar_out_npu_nocheck(self, exp_copy, result);
      return result;
    }

    at::Tensor &NPUNativeFunctions::pow_(at::Tensor &self, const at::Tensor &exp)
    {
      NPUNativeFunctions::pow_out(self, exp, self);
      return self;
    }

    at::Tensor &NPUNativeFunctions::pow_(at::Tensor &self, const at::Scalar& exp)
    {
      NPUNativeFunctions::pow_out(self, exp, self);
      return self;
    }

  } // namespace native
} // namespace at_npu
