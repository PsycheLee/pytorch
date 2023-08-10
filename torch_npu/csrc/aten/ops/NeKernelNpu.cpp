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
#include "torch_npu/csrc/core/npu/NPUException.h"
#include "torch_npu/csrc/aten/common/InnerNpuNativeFunction.h"

namespace at_npu {
namespace native {
namespace {
at::Tensor& ne_out_npu_nocheck(at::Tensor& result, const at::Tensor& self, const at::Tensor& other) {
  auto unified_result = OpPreparation::comparison_op_check(result, self, other, true);
  if(self.scalar_type() == at::kLong) {
    TORCH_NPU_WARN_ONCE("The oprator of ne is executed, Currently High Accuracy but Low Performance OP with 64-bit has been used,"
        "Please Do Some Cast at Python Functions with 32-bit for Better Performance!");
  }
  OpCommand cmd;
  cmd.Name("NotEqual")
    .Expect(unified_result)
    .Input(self)
    .Input(other)
    .Output(result)
    .Run();

  return result;
}

at::Tensor& ne_out_npu_nocheck(at::Tensor& result, const at::Tensor& self, const at::Scalar& other) {
  if(self.scalar_type() == at::kLong) {
    TORCH_NPU_WARN_ONCE("The oprator of ne is executed, Currently High Accuracy but Low Performance OP with 64-bit has been used,"
        "Please Do Some Cast at Python Functions with 32-bit for Better Performance!");
  }
  OpCommand cmd;
  cmd.Name("NotEqual")
    .Input(self)
    .Input(other, self.scalar_type())
    .Output(result)
    .Run();

  return result;
}

at::Tensor& ne_out_nocheck(at::Tensor& result, const at::Tensor& self, const at::Tensor& other) {
  at::ScalarType calculate_type = at::native::result_type(self, other);
  auto self_cast = get_cast_input(self, calculate_type);
  auto other_cast = get_cast_input(other, calculate_type);

  auto result_type = result.scalar_type();
  at::Tensor result_cast = (result_type != at::kBool) ? NPUNativeFunctions::npu_dtype_cast(result, at::kBool) : result;
  if (!NpuUtils::check_match(&result_cast)) {
    at::Tensor contiguous_result = NpuUtils::format_contiguous(result_cast);
    ne_out_npu_nocheck(contiguous_result, self_cast, other_cast);
    NpuUtils::format_fresh_view(result_cast, contiguous_result);
  } else {
    ne_out_npu_nocheck(result_cast, self_cast, other_cast);
  }

  if (result_type != at::kBool) {
    result_cast = NPUNativeFunctions::npu_dtype_cast(result_cast, result_type);
    result.copy_(result_cast);
  }
  return result;
}
} // namespace

at::Tensor get_cast_input(const at::Tensor& self, at::ScalarType calculate_type) {
  at::Tensor self_cast = (self.dtype() == calculate_type) ? self :
      NPUNativeFunctions::npu_dtype_cast(self, calculate_type);
  self_cast = OpPreparation::CastBackToOriFormat(self_cast);
  return self_cast;
}

void check_same_device(const at::Tensor& self, const at::Tensor& other) {
  TORCH_CHECK(self.device() == other.device(),
        "Expected all tensors to be on the same device, but found at least two devices, ",
        (self.device().type() == at_npu::key::NativeDeviceType ? "npu" : "cpu"),
        " and ",
        (other.device().type() == at_npu::key::NativeDeviceType ? "npu! " : "cpu! "));
}

at::Tensor& NPUNativeFunctions::ne_out(const at::Tensor& self, const at::Tensor& other, at::Tensor& result) {
  if (OpPreparation::IsCPUScalar(other)) {
    return NPUNativeFunctions::ne_out(self, other.item(), result);
  } else if (OpPreparation::IsCPUScalar(self)) {
    return NPUNativeFunctions::ne_out(other, self.item(), result);
  } else {
    check_same_device(self, other);
    auto output_size = broadcast_ops_npu_output_size(self, other);
    OpPreparation::CheckOut(
        {self, other},
        result,
        result,
        output_size);

    ne_out_nocheck(result, self, other);
    return result;
  }
}

at::Tensor& NPUNativeFunctions::ne_out(const at::Tensor& self, const at::Scalar& other, at::Tensor& result) {
  at::ScalarType calculate_type = at::native::result_type(self, other);
  auto self_cast = get_cast_input(self, calculate_type);
  OpPreparation::CheckOut(
      {self},
      result,
      result,
      self.sizes());

  auto result_type = result.scalar_type();
  at::Tensor result_cast = (result_type != at::kBool) ? NPUNativeFunctions::npu_dtype_cast(result, at::kBool) : result;
  if (!NpuUtils::check_match(&result_cast)) {
    at::Tensor contiguous_result = NpuUtils::format_contiguous(result_cast);
    ne_out_npu_nocheck(contiguous_result, self_cast, other);
    NpuUtils::format_fresh_view(result_cast, contiguous_result);
  } else {
    ne_out_npu_nocheck(result_cast, self_cast, other);
  }

  if (result_type != at::kBool) {
    result_cast = NPUNativeFunctions::npu_dtype_cast(result_cast, result_type);
    result.copy_(result_cast);
  }
  return result;
}

at::Tensor NPUNativeFunctions::ne(const at::Tensor& self, const at::Tensor& other) {
  if (OpPreparation::IsCPUScalar(other)) {
    return NPUNativeFunctions::ne(self, other.item());
  } else if (OpPreparation::IsCPUScalar(self)) {
    return NPUNativeFunctions::ne(other, self.item());
  } else {
    check_same_device(self, other);
    at::ScalarType calculate_type = at::native::result_type(self, other);
    auto self_cast = get_cast_input(self, calculate_type);
    auto other_cast = get_cast_input(other, calculate_type);

    auto output_size = broadcast_ops_npu_output_size(self_cast, other_cast);
    at::Tensor result = OpPreparation::ApplyTensorWithSizes(
        output_size,
        self_cast.options().dtype(at::kBool));

    ne_out_npu_nocheck(result, self_cast, other_cast);
    return result;
  }
}

at::Tensor NPUNativeFunctions::ne(const at::Tensor& self, const at::Scalar& other) {
  at::ScalarType calculate_type = at::native::result_type(self, other);
  auto self_cast = get_cast_input(self, calculate_type);
  at::Tensor result = OpPreparation::ApplyTensor(self, self.options().dtype(at::kBool));
  ne_out_npu_nocheck(result, self_cast, other);
  return result;
}

at::Tensor& NPUNativeFunctions::ne_(at::Tensor& self, const at::Tensor& other) {
  if (OpPreparation::IsCPUScalar(other)) {
    return NPUNativeFunctions::ne_out(self, other.item(), self);
  } else {
    auto output_size = broadcast_ops_npu_output_size(self, other);
    TORCH_CHECK(array_to_small_vector(self.sizes()) == output_size,
        "output with shape ", self.sizes(), " doesn't match the broadcast shape ", output_size);

    check_same_device(self, other);
    OpPreparation::CheckMemory({self, other}, {self});
    ne_out_nocheck(self, self, other);
    return self;
  }
}

at::Tensor& NPUNativeFunctions::ne_(at::Tensor& self, const at::Scalar& other) {
  return NPUNativeFunctions::ne_out(self, other, self);
}
} // namespace native
} // namespace at_npu
