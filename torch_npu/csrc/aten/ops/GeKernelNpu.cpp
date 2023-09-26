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
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/aten/common/InnerNpuNativeFunction.h"

namespace at_npu {
namespace native {
namespace {
at::Tensor& ge_out_npu_nocheck(at::Tensor& result, const at::Tensor& self, const at::Tensor& other) {
  auto unified_result = OpPreparation::comparison_op_check(result, self, other, true);
  OpCommand cmd;
  cmd.Name("GreaterEqual")
     .Expect(unified_result)
     .Input(self)
     .Input(other)
     .Output(result)
     .Run();

  return result;
}

at::Tensor& ge_out_npu_nocheck(at::Tensor& result, const at::Tensor& self, at::Scalar other) {
  OpCommand cmd;
  cmd.Name("GreaterEqual")
     .Input(self)
     .Input(other, self.scalar_type())
     .Output(result)
     .Run();

  return result;
}

at::ScalarType get_ge_calculate_type(const at::Tensor& self, const at::Tensor& other) {
  at::ScalarType calculate_type = at::native::result_type(self, other);
  if (calculate_type == at::kInt ||calculate_type == at::kBool) {
    calculate_type = at::kFloat; 
  }
  return calculate_type;
}

at::ScalarType get_ge_calculate_type(const at::Tensor& self, at::Scalar other) {
  at::ScalarType calculate_type = at::native::result_type(self, other);
  if (calculate_type == at::kInt ||calculate_type == at::kBool) {
    calculate_type = at::kFloat; 
  }
  return calculate_type;
}
} // namespace

at::Tensor& NPUNativeFunctions::ge_out(const at::Tensor& self, const at::Tensor& other, at::Tensor& result) {
  if (OpPreparation::IsCPUScalar(other)) {
    return NPUNativeFunctions::ge_out(self, other.item(), result);
  } else if (OpPreparation::IsCPUScalar(self)) {
    return NPUNativeFunctions::le_out(other, self.item(), result);
  } else {
    auto output_size = broadcast_ops_npu_output_size(self, other);
    OpPreparation::CheckOut(
        {self, other},
        result,
        result,
        output_size);

    TORCH_CHECK(self.device() == other.device(),
        "Expected all tensors to be on the same device, but found at least two devices, ",
        (self.device().type() == at_npu::key::NativeDeviceType ? "npu" : "cpu"),
        " and ",
        (other.device().type() == at_npu::key::NativeDeviceType ? "npu! " : "cpu! "));

    auto calculate_type = get_ge_calculate_type(self, other);
    auto self_cast = OpPreparation::get_cast_input(self, calculate_type);
    auto other_cast = OpPreparation::get_cast_input(other, calculate_type);

    auto result_type = result.scalar_type();
    at::Tensor result_cast = (result_type != at::kBool) ? NPUNativeFunctions::npu_dtype_cast(result, at::kBool) : result;
    if (!NpuUtils::check_match(&result_cast)) {
      at::Tensor contiguous_result = NpuUtils::format_contiguous(result_cast);
      ge_out_npu_nocheck(contiguous_result, self_cast, other_cast);
      NpuUtils::format_fresh_view(result_cast, contiguous_result);
    } else {
      ge_out_npu_nocheck(result_cast, self_cast, other_cast);
    }

    if (result_type != at::kBool) {
      result_cast = NPUNativeFunctions::npu_dtype_cast(result_cast, result_type);
      result.copy_(result_cast);
    }
    return result;
  }
}

at::Tensor& NPUNativeFunctions::ge_out(const at::Tensor& self, at::Scalar other, at::Tensor& result) {
  auto calculate_type = get_ge_calculate_type(self, other);
  auto self_cast = OpPreparation::get_cast_input(self, calculate_type);
  OpPreparation::CheckOut(
      {self_cast},
      result,
      result,
      self.sizes());

  auto result_type = result.scalar_type();
  at::Tensor result_cast = (result_type != at::kBool) ? NPUNativeFunctions::npu_dtype_cast(result, at::kBool) : result;
  if (!NpuUtils::check_match(&result_cast)) {
    at::Tensor contiguous_result = NpuUtils::format_contiguous(result_cast);
    ge_out_npu_nocheck(contiguous_result, self_cast, other);
    NpuUtils::format_fresh_view(result_cast, contiguous_result);
  } else {
    ge_out_npu_nocheck(result_cast, self_cast, other);
  }

  if (result_type != at::kBool) {
    result_cast = NPUNativeFunctions::npu_dtype_cast(result_cast, result_type);
    result.copy_(result_cast);
  }
  return result;
}

at::Tensor NPUNativeFunctions::ge(const at::Tensor& self, const at::Tensor& other) {
  if (OpPreparation::IsCPUScalar(other)) {
    return NPUNativeFunctions::ge(self, other.item());
  } else if (OpPreparation::IsCPUScalar(self)) {
    return NPUNativeFunctions::le(other, self.item());
  } else {
    TORCH_CHECK(self.device() == other.device(),
        "Expected all tensors to be on the same device, but found at least two devices, ",
        (self.device().type() == at_npu::key::NativeDeviceType ? "npu" : "cpu"),
        " and ",
        (other.device().type() == at_npu::key::NativeDeviceType ? "npu! " : "cpu! "));

    auto calculate_type = get_ge_calculate_type(self, other);
    auto self_cast = OpPreparation::get_cast_input(self, calculate_type);
    auto other_cast = OpPreparation::get_cast_input(other, calculate_type);

    auto output_size = broadcast_ops_npu_output_size(self_cast, other_cast);
    at::Tensor result = OpPreparation::ApplyTensorWithSizes(
        output_size,
        self_cast.options().dtype(at::kBool));

    ge_out_npu_nocheck(result, self_cast, other_cast);
    return result;
  }
}

at::Tensor NPUNativeFunctions::ge(const at::Tensor& self, at::Scalar other) {
  auto calculate_type = get_ge_calculate_type(self, other);
  auto self_cast = OpPreparation::get_cast_input(self, calculate_type);
  at::Tensor result = OpPreparation::ApplyTensor(self, self.options().dtype(at::kBool));
  ge_out_npu_nocheck(result, self_cast, other);
  return result;
}

at::Tensor& NPUNativeFunctions::ge_(at::Tensor& self, const at::Tensor& other) {
  return NPUNativeFunctions::ge_out(self, other, self);
}

at::Tensor& NPUNativeFunctions::ge_(at::Tensor& self, at::Scalar other) {
  return NPUNativeFunctions::ge_out(self, other, self);
}
} // namespace native
} // namespace at_npu
