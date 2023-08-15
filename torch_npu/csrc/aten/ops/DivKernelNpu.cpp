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

namespace at_npu {
namespace native {

at::Tensor& div_scalar_out_nocheck(at::Tensor& result, const at::Tensor& self, at::Scalar other) {
  auto unified_result = OpPreparation::binary_op_check(result, self, other, true);
  OpCommand cmd;
  cmd.Name("RealDiv")
      .Expect(unified_result)
      .Input(self)
      .Input(other, self.scalar_type())
      .Output(result)
      .Run();

  return result;
}

at::Tensor& div_scalar_out_nocheck(at::Tensor& result, at::Scalar self, const at::Tensor& other) {
  auto unified_result = OpPreparation::binary_op_check(result, other, self, true);
  OpCommand cmd;
  cmd.Name("RealDiv")
      .Expect(unified_result)
      .Input(self, other.scalar_type())
      .Input(other)
      .Output(result)
      .Run();

  return result;
}

at::Tensor& div_out_nocheck(at::Tensor& result, const at::Tensor& self, const at::Tensor& other) {
  // executing the NPU operator
  if (OpPreparation::IsCPUScalar(other)) {
    div_scalar_out_nocheck(result, self, other.item());
  } else if (OpPreparation::IsCPUScalar(self)) {
    div_scalar_out_nocheck(result, self.item(), other);
  } else {
    auto unified_result = OpPreparation::binary_op_check(result, self, other, true);
    at_npu::native::OpCommand cmd;
    cmd.Name("RealDiv")
        .Expect(unified_result)
        .Input(self)
        .Input(other)
        .Output(result)
        .Run();
  }

  return result;
}

at::ScalarType get_divide_high_type(const at::Tensor& self, const at::Tensor& other) {
  at::ScalarType high_type = at::native::result_type(self, other);
  if (isIntegralType(high_type, true)) {
    high_type = at::kFloat;
  }
  return high_type;
}

void div_torch_check(std::string rounding_mode) {
  TORCH_CHECK((rounding_mode == "true" || rounding_mode == "trunc" || rounding_mode == "floor"),
      "div expected rounding_mode to be one of 'true', 'trunc', or 'floor' "
      "but found '", rounding_mode, "'");
}

at::Tensor& NPUNativeFunctions::div_out(const at::Tensor& self, const at::Tensor& other, at::Tensor& result) {
  // calculate the output size
  bool is_self_wrapped = CalcuOpUtil::IsScalarWrappedToTensor(self) || OpPreparation::IsCPUScalar(self);
  at::Tensor output_tensor = is_self_wrapped ? other : self;
  auto result_type = result.scalar_type();
  auto output_size = broadcast_ops_npu_output_size(self, other);
  OpPreparation::CheckOut(
      {self, other},
      result,
      CalcuOpUtil::GetTensorNpuFormat(output_tensor),
      result_type,
      output_size);

  auto calculate_type = get_divide_high_type(self, other);
  TORCH_CHECK(canCast(calculate_type, result_type),
      "result type ", calculate_type, " can't be cast to the desired output type ", result_type);

  at::Tensor self_cast = (self.scalar_type() == calculate_type) ? self : self.to(calculate_type);
  at::Tensor other_cast = (other.scalar_type() == calculate_type) ? other : other.to(calculate_type);

  at::Tensor result_cast = (result_type == calculate_type) ? result : NPUNativeFunctions::npu_dtype_cast(result, calculate_type);
  if (!NpuUtils::check_match(&result_cast)) {
    at::Tensor contiguous_result = NpuUtils::format_contiguous(result_cast);
    div_out_nocheck(contiguous_result, self_cast, other_cast);
    NpuUtils::format_fresh_view(result_cast, contiguous_result);
  } else {
    div_out_nocheck(result_cast, self_cast, other_cast);
  }

  if (result_type != calculate_type) {
    result_cast = NPUNativeFunctions::npu_dtype_cast(result_cast, result_type);
    result.copy_(result_cast);
  }
  return result;
}

at::Tensor& NPUNativeFunctions::div_out(
    const at::Tensor& self,
    const at::Tensor& other,
    std::string rounding_mode,
    at::Tensor& result) {
  div_torch_check(rounding_mode);

  if (rounding_mode == "floor") {
    NPUNativeFunctions::floor_divide_out(self, other, result);
    return result;
  }
  NPUNativeFunctions::div_out(self, other, result);
  if (rounding_mode == "trunc") {
    NPUNativeFunctions::trunc_(result);
  }

  return result;
}

at::Tensor NPUNativeFunctions::div(const at::Tensor& self, const at::Tensor& other) {
  auto high_type = get_divide_high_type(self, other);
  at::Tensor self_temp = (self.scalar_type() == high_type) ? self : self.to(high_type);
  at::Tensor other_temp = (other.scalar_type() == high_type) ? other : other.to(high_type);

  bool is_self_wrapped = CalcuOpUtil::IsScalarWrappedToTensor(self_temp) || OpPreparation::IsCPUScalar(self_temp);
  at::Tensor output_tensor = is_self_wrapped ? other_temp : self_temp;
  auto output_size = broadcast_ops_npu_output_size(self_temp, other_temp);

  at::Tensor result = OpPreparation::ApplyTensor(output_tensor, output_size);
  div_out_nocheck(result, self_temp, other_temp);

  return result;
}

at::Tensor NPUNativeFunctions::div(const at::Tensor& self, at::Scalar other) {
  at::Tensor result = OpPreparation::ApplyTensor(self);
  div_scalar_out_nocheck(result, self, other);

  return result;
}

at::Tensor NPUNativeFunctions::div(
    const at::Tensor& self,
    at::Scalar other,
    std::string rounding_mode) {
  div_torch_check(rounding_mode);

  if (rounding_mode == "floor") {
    return NPUNativeFunctions::floor_divide(self, other);
  }
  at::Tensor true_div_res = NPUNativeFunctions::div(self, other);
  if (rounding_mode == "true") {
    return true_div_res;
  } else if (rounding_mode == "trunc") {
    return NPUNativeFunctions::trunc(true_div_res);
  }
}

at::Tensor NPUNativeFunctions::div(
    const at::Tensor& self,
    const at::Tensor& other,
    std::string rounding_mode) {
  div_torch_check(rounding_mode);

  if (rounding_mode == "floor") {
    return NPUNativeFunctions::floor_divide(self, other);
  }
  at::Tensor true_div_res = NPUNativeFunctions::div(self, other);
  if (rounding_mode == "true") {
    return true_div_res;
  } else if (rounding_mode == "trunc") {
    return NPUNativeFunctions::trunc(true_div_res);
  }
}

at::Tensor& NPUNativeFunctions::div_(at::Tensor& self, const at::Tensor& other) {
  return NPUNativeFunctions::div_out(self, other, self);
}

at::Tensor& NPUNativeFunctions::div_(at::Tensor& self, at::Scalar other) {
  if (!NpuUtils::check_match(&self)) {
    at::Tensor contiguousSelf = NpuUtils::format_contiguous(self);
    div_scalar_out_nocheck(contiguousSelf,contiguousSelf, other);
    NpuUtils::format_fresh_view(self, contiguousSelf);
  } else {
    div_scalar_out_nocheck(self, self, other);
  }
  return self;
}

at::Tensor &NPUNativeFunctions::div_(
    at::Tensor &self,
    at::Scalar other,
    std::string rounding_mode) {
  div_torch_check(rounding_mode);

  if (rounding_mode == "floor") {
    return NPUNativeFunctions::floor_divide_(self, other);
  }
  NPUNativeFunctions::div_(self, other);
  if (rounding_mode == "true") {
    return self;
  } else if (rounding_mode == "trunc") {
    return NPUNativeFunctions::trunc_(self);
  }
}

at::Tensor& NPUNativeFunctions::div_(
    at::Tensor& self,
    const at::Tensor& other,
    std::string rounding_mode) {
  return NPUNativeFunctions::div_out(self, other, rounding_mode, self);
}

} // namespace native
} // namespace at_npu
