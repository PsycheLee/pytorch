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
at::Tensor &heaviside_out_npu_nocheck(at::Tensor &result,
                                      const at::Tensor &self,
                                      const at::Tensor &values) {
  auto unified_result =
      OpPreparation::binary_op_check(result, self, values, true);
  OpCommand cmd;
  cmd.Name("Heaviside")
      .Expect(unified_result)
      .Input(self)
      .Input(values)
      .Output(result)
      .Run();

  return result;
}

at::Tensor NPUNativeFunctions::heaviside(const at::Tensor &self,
                                         const at::Tensor &values) {
  auto outputSize = broadcast_ops_npu_output_size(self, values);
  at::Tensor result = OpPreparation::ApplyTensor(self, outputSize);
  heaviside_out_npu_nocheck(result, self, values);
  return result;
}

at::Tensor &NPUNativeFunctions::heaviside_out(const at::Tensor &self,
                                              const at::Tensor &values,
                                              at::Tensor &result) {
  at::Tensor output_tensor =
      CalcuOpUtil::is_scalar_wrapped_to_tensor(self) ? values : self;
  auto outputSize = broadcast_ops_npu_output_size(self, values);
  OpPreparation::CheckOut({self}, result,
                          CalcuOpUtil::get_tensor_npu_format(output_tensor),
                          self.scalar_type(), outputSize);
  heaviside_out_npu_nocheck(result, self, values);
  return result;
}

at::Tensor &NPUNativeFunctions::heaviside_(at::Tensor &self,
                                           const at::Tensor &values) {
  c10::SmallVector<at::Tensor, N> inputs = {self, values};
  c10::SmallVector<at::Tensor, N> outputs = {self};
  CalcuOpUtil::check_memory_over_laps(inputs, outputs);

  if (!NpuUtils::check_match(&self)) {
    at::Tensor contiguousSelf = NpuUtils::format_contiguous(self);
    at::Tensor result =
        heaviside_out_npu_nocheck(contiguousSelf, contiguousSelf, values);
    NpuUtils::format_fresh_view(self, result);
  } else {
    heaviside_out_npu_nocheck(self, self, values);
  }
  return self;
}

} // namespace native
} // namespace at_npu
