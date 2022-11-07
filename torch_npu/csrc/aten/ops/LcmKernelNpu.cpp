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

#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"

namespace at_npu {
namespace native {
at::ScalarType get_lcm_output_dtype(const at::ScalarType &t1,
                                    const at::ScalarType &t2) {
  const std::set<at::ScalarType> supported_types{at::kInt, at::kLong};
  if (supported_types.find(t1) == supported_types.end() ||
      supported_types.find(t2) == supported_types.end()) {
    AT_ERROR("Unsupported type for lcm op.");
  }
  if (t1 == at::kInt && t2 == at::kInt) {
    return at::kInt;
  } else if (t1 == at::kLong && t2 == at::kLong) {
    return at::kLong;
  } else if (t1 == at::kInt && t2 == at::kLong) {
    return at::kLong;
  } else if (t1 == at::kLong && t2 == at::kInt) {
    return at::kLong;
  } else {
    AT_ERROR("Unsupported type for lcm op.");
  }
}

at::Tensor &lcm_out_npu_nocheck(at::Tensor &result, const at::Tensor &self,
                                const at::Tensor &other) {
  at::Tensor selfCast = self;
  at::Tensor otherCast = other;
  if (self.dtype() == at::kLong) {
    otherCast = otherCast.to(at::kLong);
  }
  if (other.dtype() == at::kLong) {
    selfCast = selfCast.to(at::kLong);
  }

  auto unified_result =
      OpPreparation::binary_op_check(result, selfCast, otherCast, true);

  OpCommand cmd;
  cmd.Name("Lcm")
      .Expect(unified_result)
      .Input(selfCast)
      .Input(otherCast)
      .Output(result)
      .Run();

  return result;
}

at::Tensor NPUNativeFunctions::lcm(const at::Tensor &self,
                                   const at::Tensor &other) {
  at::Tensor formatCastOfSelf = OpPreparation::CastBackToOriFormat(self);
  at::Tensor formatCastOfOther = OpPreparation::CastBackToOriFormat(other);
  auto output_dtype = get_lcm_output_dtype(formatCastOfSelf.scalar_type(),
                                           formatCastOfOther.scalar_type());
  // calculate the output size
  auto outputSize =
      broadcast_ops_npu_output_size(formatCastOfSelf, formatCastOfOther);

  // construct the output tensor of the NPU
  at::Tensor result = OpPreparation::ApplyTensorWithSizes(
      outputSize, formatCastOfSelf.options().dtype(output_dtype));

  // calculate the output result of the NPU
  lcm_out_npu_nocheck(result, formatCastOfSelf, formatCastOfOther);
  return result;
}

at::Tensor &NPUNativeFunctions::lcm_out(const at::Tensor &self,
                                        const at::Tensor &other,
                                        at::Tensor &result) {
  at::Tensor formatCastOfSelf = OpPreparation::CastBackToOriFormat(self);
  at::Tensor formatCastOfOther = OpPreparation::CastBackToOriFormat(other);
  auto output_dtype = get_lcm_output_dtype(formatCastOfSelf.scalar_type(),
                                           formatCastOfOther.scalar_type());
  auto output_size =
      broadcast_ops_npu_output_size(formatCastOfSelf, formatCastOfOther);
  OpPreparation::CheckOut({self, other}, result, ACL_FORMAT_ND, output_dtype,
                          output_size);

  lcm_out_npu_nocheck(result, self, other);

  return result;
}

at::Tensor &NPUNativeFunctions::lcm_(at::Tensor &self,
                                     const at::Tensor &other) {
  c10::SmallVector<at::Tensor, N> inputs = {self, other};
  c10::SmallVector<at::Tensor, N> outputs = {self};
  CalcuOpUtil::check_memory_over_laps(inputs, outputs);

  at::Tensor result = OpPreparation::ApplyTensor(
      self, self.options().dtype(at::ScalarType::Byte));
  auto output_dtype =
      get_lcm_output_dtype(self.scalar_type(), other.scalar_type());
  result = result.to(output_dtype);

  if (!NpuUtils::check_match(&self)) {
    at::Tensor contiguousSelf = NpuUtils::format_contiguous(self);
    // contiguousSelf = contiguousSelf.to(output_dtype);
    lcm_out_npu_nocheck(result, contiguousSelf, other);
    // NpuUtils::format_fresh_view(self, result);
  } else {

    lcm_out_npu_nocheck(result, self, other);
  }
  result = result.to(self.scalar_type());
  NpuUtils::format_fresh_view(self, result);
  return self;
}
} // namespace native
} // namespace at_npu
