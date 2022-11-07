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
at::Tensor &hypot_out_npu_nocheck(at::Tensor &result, const at::Tensor &self,
                                  const at::Tensor &other) {
  auto unified_result =
      OpPreparation::binary_op_check(result, self, other, true);
  OpCommand cmd;
  cmd.Name("Hypot")
      .Expect(unified_result)
      .Input(self)
      .Input(other)
      .Output(result)
      .Run();

  return result;
}

at::Tensor NPUNativeFunctions::hypot(const at::Tensor &self,
                                     const at::Tensor &other) {
  // calculate the output size
  auto output_size = broadcast_ops_npu_output_size(self, other);
  // construct the output tensor of the NPU
  at::Tensor result =
      OpPreparation::ApplyTensorWithSizes(output_size, self.options());
  // calculate the output result of the NPU
  hypot_out_npu_nocheck(result, self, other);
  return result;
}

at::Tensor &NPUNativeFunctions::hypot_out(const at::Tensor &self,
                                          const at::Tensor &other,
                                          at::Tensor &result) {
  at::Tensor output_tensor =
      CalcuOpUtil::is_scalar_wrapped_to_tensor(self) ? other : self;
  auto output_size = broadcast_ops_npu_output_size(self, other);
  OpPreparation::CheckOut({self}, result,
                          CalcuOpUtil::get_tensor_npu_format(output_tensor),
                          self.scalar_type(), output_size);
  hypot_out_npu_nocheck(result, self, other);
  return result;
}

at::Tensor &NPUNativeFunctions::hypot_(at::Tensor &self,
                                       const at::Tensor &other) {
  c10::SmallVector<at::Tensor, N> inputs = {self, other};
  c10::SmallVector<at::Tensor, N> outputs = {self};
  CalcuOpUtil::check_memory_over_laps(inputs, outputs);

  if (!NpuUtils::check_match(&self)) {
    at::Tensor contiguousSelf = NpuUtils::format_contiguous(self);
    NpuUtils::format_fresh_view(self, contiguousSelf);
  } else {
    hypot_out_npu_nocheck(self, self, other);
  }
  return self;
}

} // namespace native
} // namespace at_npu