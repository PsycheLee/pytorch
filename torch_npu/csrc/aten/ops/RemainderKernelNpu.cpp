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
namespace {
at::Tensor& remainder_out_scalar_npu_nocheck(
    at::Tensor& result,
    const at::Tensor& self,
    const at::Scalar& other) {
  OpCommand cmd;
  cmd.Name("FloorMod")
      .Input(self)
      .Input(other, self.scalar_type())
      .Output(result)
      .Run();
  return result;
}

at::Tensor& remainder_out_scalar_npu_nocheck(
    at::Tensor& result,
    const at::Scalar& self,
    const at::Tensor& other) {
  OpCommand cmd;
  cmd.Name("FloorMod")
      .Input(self, other.scalar_type())
      .Input(other)
      .Output(result)
      .Run();
  return result;
}

at::Tensor& remainder_out_tensor_npu_nocheck(
    at::Tensor& result,
    const at::Tensor& self,
    const at::Tensor& other) {
  auto unified_result = OpPreparation::binary_op_check(result, self, other, true);
  OpCommand cmd;
  cmd.Name("FloorMod")
      .Expect(unified_result)
      .Input(self)
      .Input(other)
      .Output(result)
      .Run();
  return result;
}

at::Tensor& remainder_out_nocheck(
    at::Tensor& result,
    const at::Tensor& self,
    const at::Tensor& other,
    at::ScalarType calculate_type,
    at::ScalarType result_type) {
  at::Tensor self_cast = (self.dtype() == calculate_type) ? self :
      NPUNativeFunctions::npu_dtype_cast(self, calculate_type);
  at::Tensor other_cast = (other.dtype() == calculate_type) ? other :
      NPUNativeFunctions::npu_dtype_cast(other, calculate_type);
  at::Tensor result_cast = (result_type == calculate_type) ? result :
      NPUNativeFunctions::npu_dtype_cast(result, calculate_type);

  if (!NpuUtils::check_match(&result_cast)) {
    at::Tensor contiguous_result = NpuUtils::format_contiguous(result_cast);
    remainder_out_tensor_npu_nocheck(contiguous_result, self_cast, other_cast);
    NpuUtils::format_fresh_view(result_cast, contiguous_result);
  } else {
    remainder_out_tensor_npu_nocheck(result_cast, self_cast, other_cast);
  }

  if (result_type != calculate_type) {
    result_cast = NPUNativeFunctions::npu_dtype_cast(result_cast, result_type);
    result.copy_(result_cast);
  }
  return result;
}

at::Tensor& remainder_out_scalar(
    at::Tensor& result,
    const at::Scalar& self,
    const at::Tensor& other) {
  at::ScalarType calculate_type = at::native::result_type(other, self);
  at::ScalarType result_type = result.scalar_type();
  TORCH_CHECK(canCast(calculate_type, result_type), "result type ", calculate_type,
      " can't be cast to the desired output type ", result_type);

  at::Tensor other_cast = (other.dtype() == calculate_type) ? other :
      NPUNativeFunctions::npu_dtype_cast(other, calculate_type);
  at::Tensor result_cast = (result_type == calculate_type) ? result :
      NPUNativeFunctions::npu_dtype_cast(result, calculate_type);

  OpPreparation::CheckOut(
      {other},
      result,
      result,
      other.sizes());

  if (!NpuUtils::check_match(&result_cast)) {
    at::Tensor contiguous_result = NpuUtils::format_contiguous(result_cast);
    remainder_out_scalar_npu_nocheck(contiguous_result, self, other_cast);
    NpuUtils::format_fresh_view(result_cast, contiguous_result);
  } else {
    remainder_out_scalar_npu_nocheck(result_cast, self, other_cast);
  }

  if (result_type != calculate_type) {
    result_cast = NPUNativeFunctions::npu_dtype_cast(result_cast, result_type);
    result.copy_(result_cast);
  }
  return result;
}
} // namespace

at::Tensor& NPUNativeFunctions::remainder_out(
    const at::Tensor& self,
    const at::Scalar& other,
    at::Tensor& result) {
  OpPreparation::CheckOut(
      {self},
      result,
      result,
      self.sizes());

  at::ScalarType calculate_type = at::native::result_type(self, other);
  at::ScalarType result_type = result.scalar_type();
  TORCH_CHECK(canCast(calculate_type, result_type), "result type ", calculate_type,
      " can't be cast to the desired output type ", result_type);

  at::Tensor self_cast = (self.dtype() == calculate_type) ? self :
      NPUNativeFunctions::npu_dtype_cast(self, calculate_type);
  at::Tensor result_cast = (result_type == calculate_type) ? result :
      NPUNativeFunctions::npu_dtype_cast(result, calculate_type);

  if (!NpuUtils::check_match(&result_cast)) {
    at::Tensor contiguous_result = NpuUtils::format_contiguous(result_cast);
    remainder_out_scalar_npu_nocheck(contiguous_result, self_cast, other);
    NpuUtils::format_fresh_view(result_cast, contiguous_result);
  } else {
    remainder_out_scalar_npu_nocheck(result_cast, self_cast, other);
  }

  if (result_type != calculate_type) {
    result_cast = NPUNativeFunctions::npu_dtype_cast(result_cast, result_type);
    result.copy_(result_cast);
  }
  return result;
}

at::Tensor& NPUNativeFunctions::remainder_out(
    const at::Tensor& self,
    const at::Tensor& other,
    at::Tensor& result) {
  if (OpPreparation::IsCPUScalar(other)) {
    return NPUNativeFunctions::remainder_out(self, other.item(), result);
  } else if (OpPreparation::IsCPUScalar(self)) {
    return remainder_out_scalar(result, self.item(), other);
  } else {
    auto output_size = broadcast_ops_npu_output_size(self, other);
    OpPreparation::CheckOut(
        {self, other},
        result,
        result,
        output_size);

    at::ScalarType calculate_type = at::native::result_type(self, other);
    at::ScalarType result_type = result.scalar_type();
    TORCH_CHECK(canCast(calculate_type, result_type), "result type ", calculate_type,
        " can't be cast to the desired output type ", result_type);

    TORCH_CHECK(self.device() == other.device(),
        "Expected all tensors to be on the same device, but found at least two devices, ",
        (self.device().type() == at_npu::key::NativeDeviceType ? "npu" : "cpu"),
        " and ",
        (other.device().type() == at_npu::key::NativeDeviceType ? "npu! " : "cpu! "));

    remainder_out_nocheck(result, self, other, calculate_type, result_type);
    return result;
  }
}

at::Tensor NPUNativeFunctions::remainder(const at::Tensor& self, const at::Tensor& other) {
  if (OpPreparation::IsCPUScalar(other)) {
    return NPUNativeFunctions::remainder(self, other.item());
  } else if (OpPreparation::IsCPUScalar(self)) {
    return NPUNativeFunctions::remainder(self.item(), other);
  } else {
    TORCH_CHECK(self.device() == other.device(),
        "Expected all tensors to be on the same device, but found at least two devices, ",
        (self.device().type() == at_npu::key::NativeDeviceType ? "npu" : "cpu"),
        " and ",
        (other.device().type() == at_npu::key::NativeDeviceType ? "npu! " : "cpu! "));

    at::ScalarType calculate_type = at::native::result_type(self, other);
    at::Tensor self_cast = (self.dtype() == calculate_type) ? self :
        NPUNativeFunctions::npu_dtype_cast(self, calculate_type);
    at::Tensor other_cast = (other.dtype() == calculate_type) ? other :
        NPUNativeFunctions::npu_dtype_cast(other, calculate_type);

    auto output_size = broadcast_ops_npu_output_size(self, other);
    at::Tensor result = OpPreparation::ApplyTensor(self_cast, output_size);
    remainder_out_tensor_npu_nocheck(result, self_cast, other_cast);
    return result;
  }
}

at::Tensor NPUNativeFunctions::remainder(const at::Tensor& self, const at::Scalar& other) {
  at::ScalarType calculate_type = at::native::result_type(self, other);
  at::Tensor self_cast = (self.dtype() == calculate_type) ? self :
      NPUNativeFunctions::npu_dtype_cast(self, calculate_type);
  at::Tensor result = OpPreparation::ApplyTensor(self_cast);
  remainder_out_scalar_npu_nocheck(result, self_cast, other);
  return result;
}

at::Tensor& NPUNativeFunctions::remainder_(at::Tensor& self, const at::Tensor& other) {
  if (OpPreparation::IsCPUScalar(other)) {
    return NPUNativeFunctions::remainder_out(self, other.item(), self);
  } else {
    auto output_size = broadcast_ops_npu_output_size(self, other);
    TORCH_CHECK(array_to_small_vector(self.sizes()) == output_size,
        "output with shape ", self.sizes(), " doesn't match the broadcast shape ", output_size);

    at::ScalarType calculate_type = at::native::result_type(self, other);
    at::ScalarType result_type = self.scalar_type();
    TORCH_CHECK(canCast(calculate_type, result_type), "result type ", calculate_type,
        " can't be cast to the desired output type ", result_type);

    TORCH_CHECK(self.device() == other.device(),
        "Expected all tensors to be on the same device, but found at least two devices, ",
        (self.device().type() == at_npu::key::NativeDeviceType ? "npu" : "cpu"),
        " and ",
        (other.device().type() == at_npu::key::NativeDeviceType ? "npu! " : "cpu! "));

    OpPreparation::CheckMemory({self, other}, {self});
    remainder_out_nocheck(self, self, other, calculate_type, result_type);
    return self;
  }
}

at::Tensor& NPUNativeFunctions::remainder_(at::Tensor& self, const at::Scalar& other) {
  return NPUNativeFunctions::remainder_out(self, other, self);
}

at::Tensor NPUNativeFunctions::remainder(const at::Scalar& self, const at::Tensor& other) {
  at::ScalarType calculate_type = at::native::result_type(other, self);
  at::Tensor other_cast = (other.dtype() == calculate_type) ? other :
      NPUNativeFunctions::npu_dtype_cast(other, calculate_type);
  at::Tensor result = OpPreparation::ApplyTensor(other_cast);
  remainder_out_scalar_npu_nocheck(result, self, other_cast);
  return result;
}
} // namespace native
} // namespace at_npu
