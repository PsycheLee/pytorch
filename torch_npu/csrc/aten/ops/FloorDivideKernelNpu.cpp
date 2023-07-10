// Copyright (c) 2022 Huawei Technologies Co., Ltd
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

#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu {
namespace native {

at::Tensor& floor_divide_scalar_out_nocheck(at::Tensor& result, const at::Tensor& self, at::Scalar other) {
  OpCommand cmd;
  cmd.Name("FloorDiv")
      .Input(self)
      .Input(other, self.scalar_type())
      .Output(result)
      .Run();
  return result;
}

at::Tensor& floor_divide_scalar_out_nocheck(at::Tensor& result, at::Scalar self, const at::Tensor& other) {
  OpCommand cmd;
  cmd.Name("FloorDiv")
      .Input(self, other.scalar_type())
      .Input(other)
      .Output(result)
      .Run();
  return result;
}

at::Tensor& floor_divide_out_npu_nocheck(const at::Tensor& self, const at::Tensor& other, at::Tensor& result) {
  if (OpPreparation::IsCPUScalar(other)) {
    floor_divide_scalar_out_nocheck(result, self, other.item());
  } else if (OpPreparation::IsCPUScalar(self)) {
    floor_divide_scalar_out_nocheck(result, self.item(), other);
  } else {
    OpCommand cmd;
    cmd.Name("FloorDiv")
        .Input(self)
        .Input(other)
        .Output(result)
        .Run();
  }
  return result;
}

at::Tensor& check_self_dtype_npu(at::Tensor& self) {
  if (self.dtype() == at::ScalarType::Bool ||
      self.dtype() == at::ScalarType::Int) {
    self = NPUNativeFunctions::npu_dtype_cast(self, at::ScalarType::Float);
  }
  return self;
}

at::ScalarType get_cal_type(const at::ScalarType high_type) {
  at::ScalarType cal_type = high_type;
  if (cal_type == at::ScalarType::Double) {
    cal_type = at::ScalarType::Float;
  } else if (cal_type == at::ScalarType::Long) {
    cal_type = at::ScalarType::Int;
  }
  return cal_type;
}

at::Tensor& NPUNativeFunctions::floor_divide_out(const at::Tensor& self, const at::Tensor& other, at::Tensor& result) {
  at::ScalarType high_type = at::native::result_type(self, other);
  at::ScalarType result_type = result.scalar_type();
  TORCH_CHECK(canCast(high_type, result_type),
      "result type ", high_type, " can't be cast to the desired output type ", result_type);

  at::ScalarType cal_type = get_cal_type(high_type);
  at::Tensor self_cast = self.scalar_type() != cal_type ? self.to(cal_type) : self;
  at::Tensor other_cast = other.scalar_type() != cal_type ? other.to(cal_type) : other;

  bool is_self_wrapped = CalcuOpUtil::IsScalarWrappedToTensor(self_cast) || OpPreparation::IsCPUScalar(self_cast);
  at::Tensor output_tensor = is_self_wrapped ? other_cast : self_cast;
  auto output_size = broadcast_ops_npu_output_size(self_cast, other_cast);

  OpPreparation::CheckOut(
      {self_cast, other_cast},
      result,
      CalcuOpUtil::GetTensorNpuFormat(output_tensor),
      result_type,
      output_size);

  bool result_type_is_cal_type = result_type == cal_type;
  at::Tensor result_cast = result_type_is_cal_type ? result : NPUNativeFunctions::npu_dtype_cast(result, cal_type);
  if (!NpuUtils::check_match(&result_cast)) {
    at::Tensor contiguous_result = NpuUtils::format_contiguous(result_cast);
    floor_divide_out_npu_nocheck(self_cast, other_cast, contiguous_result);
    NpuUtils::format_fresh_view(result_cast, contiguous_result);
  } else {
    floor_divide_out_npu_nocheck(self_cast, other_cast, result_cast);
  }

  if (!result_type_is_cal_type) {
    result_cast = NPUNativeFunctions::npu_dtype_cast(result_cast, result_type);
    result.copy_(result_cast);
  }
  return result;
}

at::Tensor NPUNativeFunctions::floor_divide(const at::Tensor& self, const at::Tensor& other) {
  at::ScalarType high_type = at::native::result_type(self, other);
  at::ScalarType cal_type = get_cal_type(high_type);
  at::Tensor self_cast = self.scalar_type() != cal_type ? self.to(cal_type) : self;
  at::Tensor other_cast = other.scalar_type() != cal_type ? other.to(cal_type) : other;

  bool is_self_wrapped = CalcuOpUtil::IsScalarWrappedToTensor(self_cast) || OpPreparation::IsCPUScalar(self_cast);
  at::Tensor output_tensor = is_self_wrapped ? other_cast : self_cast;
  auto output_size = broadcast_ops_npu_output_size(self_cast, other_cast);
  at::Tensor result = OpPreparation::ApplyTensor(output_tensor, output_size);

  floor_divide_out_npu_nocheck(self_cast, other_cast, result);
  if (result.scalar_type() != high_type) {
      result = NPUNativeFunctions::npu_dtype_cast(result, high_type);
  }
  return result;
}

at::Tensor NPUNativeFunctions::floor_divide(const at::Tensor& self, const at::Scalar& other) {
  at::Tensor self_cast = self;
  check_self_dtype_npu(self_cast);
  at::Tensor format_cast_self = OpPreparation::CastBackToOriFormat(self_cast);
  auto output_size = format_cast_self.sizes();
  at::Tensor result = OpPreparation::ApplyTensor(self_cast, output_size);
  floor_divide_scalar_out_nocheck(result, format_cast_self, other);
  return result;
}

at::Tensor& NPUNativeFunctions::floor_divide_(at::Tensor& self, const at::Tensor& other) {
  return NPUNativeFunctions::floor_divide_out(self, other, self);
}

at::Tensor& NPUNativeFunctions::floor_divide_(at::Tensor& self, const at::Scalar& other) {
  check_self_dtype_npu(self);
  if (!NpuUtils::check_match(&self)) {
    at::Tensor contiguous_self = NpuUtils::format_contiguous(self);
    floor_divide_scalar_out_nocheck(contiguous_self, contiguous_self, other);
    NpuUtils::format_fresh_view(self, contiguous_self);
  } else {
    floor_divide_scalar_out_nocheck(self, self, other);
  }
  return self;
}

} // namespace native
} // namespace at_npu
