// Copyright (c) 2023 Huawei Technologies Co., Ltd
// Copyright (c) 2023, Facebook CORPORATION.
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

#include <torch/csrc/autograd/custom_function.h>

#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/aten/ops/op_api/op_api_common.h"
#include "torch_npu/csrc/aten/NPUGeneratorImpl.h"
#include "torch_npu/csrc/aten/NPUNativeOpApiFunctions.h"

namespace at_npu {
namespace native {

using torch::autograd::AutogradContext;
using tensor_list = std::vector<at::Tensor>;

at::Tensor npu_moe_tutel_forward(
    const at::Tensor& self,
    const at::Tensor& gates,
    const at::Tensor& indices,
    const at::Tensor& locations,
    int64_t capacity) {
  std::cout << "npu_moe_tutel_forward running: " << std::endl;
  auto gates_size = gates.sizes();
  auto self_size = self.sizes();
  // output.shape = [batch, capacity, hidden]
  auto output_size = {gates_size[0], capacity, self_size[1]};
  std::cout << "npu_moe_tutel_forward output_size: " << std::endl;
  at::Tensor result = at::zeros(output_size, self.options());
  std::cout << "npu_moe_tutel_forward result1: " << result << std::endl;
  EXEC_NPU_CMD(aclnnMoeTutelDispatch, self, gates, indices, locations, capacity, result);
  std::cout << "npu_moe_tutel_forward result2: " << result << std::endl;
  return result;
}

at::Tensor npu_moe_tutel_data_backward(
    const at::Tensor& y_grad,
    const at::Tensor& gates,
    const at::Tensor& indices,
    const at::Tensor& locations) {
  auto gates_size = gates.sizes();
  auto grad_size = y_grad.sizes();
  c10::SmallVector <int64_t, N> output_size = {gates_size[1], grad_size[2]};
  at::Tensor result = OpPreparation::ApplyTensorWithFormat(output_size, y_grad.options(),
      CalcuOpUtil::GetTensorNpuFormat(y_grad));
  EXEC_NPU_CMD(aclnnMoeTutelCombineX, y_grad, gates, indices, locations, result);
  std::cout << "npu_moe_tutel_data_backward result: " << result << std::endl;
  return result;
}

at::Tensor npu_moe_tutel_gate_backward(
    const at::Tensor& self,
    const at::Tensor& y_grad,
    const at::Tensor& indices,
    const at::Tensor& locations) {
  at::Tensor result = OpPreparation::ApplyTensorWithFormat(indices.sizes(), y_grad.options(),
      CalcuOpUtil::GetTensorNpuFormat(y_grad));
  EXEC_NPU_CMD(aclnnMoeTutelCombineGates, self, y_grad, indices, locations, result);
  std::cout << "npu_moe_tutel_gate_backward result: " << result << std::endl;
  return result;
}

class NPUMoeTutelFunction : public torch::autograd::Function<NPUMoeTutelFunction> {
public:
  static at::Tensor forward(AutogradContext *ctx,
      const at::Tensor& self,
      const at::Tensor& gates,
      const at::Tensor& indices,
      const at::Tensor& locations,
      int64_t capacity) {
    auto self_size = self.sizes();
    auto gates_size = gates.sizes();
    std::cout << "NPUMoeTutelFunction forward: " << std::endl;
    TORCH_CHECK(
        self_size.size() == 2,
        "There should be exactly two elements (samples, hidden) in input");
    TORCH_CHECK(
        gates_size.size() == 2,
        "There should be exactly two elements (batch, samples) in gates");
    TORCH_CHECK(
        self_size[0] == gates_size[1],
        "input' samples size should be equal to gates' samples size.");
    TORCH_CHECK(
        (gates.sizes() == indices.sizes()) && (indices.sizes() == locations.sizes()),
        "Shape of gates should match shape of indices and locations");
    std::cout << "npu_moe_tutel_data check all : " << std::endl;
    at::Tensor self_contiguous = self.is_contiguous() ? self : self.contiguous();
    std::cout << "npu_moe_tutel_data self_contiguous: " << std::endl;
    auto result = npu_moe_tutel_forward(self_contiguous, gates, indices, locations, capacity);
    std::cout << "npu_moe_tutel_data result: " << std::endl;
    ctx->save_for_backward({self_contiguous, gates, indices, locations});
    return result;
  }

  static tensor_list backward(AutogradContext *ctx,
      tensor_list grad_outputs) {
    auto saved = ctx->get_saved_variables();
    auto x0 = saved[0];
    auto gates = saved[1];
    auto indices = saved[2];
    auto locations = saved[3];
    auto grad_reshape = npu_moe_tutel_data_backward(grad_outputs[0], gates, indices, locations);
    auto grad_gates = npu_moe_tutel_gate_backward(x0, grad_outputs[0], indices, locations);
    tensor_list output = {grad_reshape, grad_gates, at::Tensor(), at::Tensor(), at::Tensor()};
    return output;
  }
};

at::Tensor NPUNativeFunctions::npu_moe_tutel(
    const at::Tensor& self,
    const at::Tensor& gates,
    const at::Tensor& indices,
    const at::Tensor& locations,
    int64_t capacity) {
  std::cout << "npu_moe_tutel running  " << std::endl;
  auto result = NPUMoeTutelFunction::apply(self, gates, indices, locations, capacity);
  return result;
}

at::Tensor NPUNativeFunctions::npu_moe_tutel_data(
    const at::Tensor& y_grad,
    const at::Tensor& gates,
    const at::Tensor& indices,
    const at::Tensor& locations) {
  std::cout << "npu_moe_tutel_data running " << std::endl;
  auto gates_size = gates.sizes();
  auto grad_size = y_grad.sizes();
  c10::SmallVector <int64_t, N> output_size = {gates_size[1], grad_size[2]};
  std::cout << "npu_moe_tutel_data output_size: " << std::endl;
  at::Tensor result = OpPreparation::ApplyTensorWithFormat(output_size, y_grad.options(),
      CalcuOpUtil::GetTensorNpuFormat(y_grad));
  EXEC_NPU_CMD(aclnnMoeTutelCombineX, y_grad, gates, indices, locations, result);
  std::cout << "npu_moe_tutel_data result: " << result << std::endl;
  return result;
}

at::Tensor NPUNativeFunctions::npu_moe_tutel_gates(
    const at::Tensor& self,
    const at::Tensor& y_grad,
    const at::Tensor& indices,
    const at::Tensor& locations) {
  at::Tensor result = OpPreparation::ApplyTensorWithFormat(indices.sizes(), y_grad.options(),
      CalcuOpUtil::GetTensorNpuFormat(y_grad));
  std::cout << "npu_moe_tutel_data result1: " << result << std::endl;
  EXEC_NPU_CMD(aclnnMoeTutelCombineGates, self, y_grad, indices, locations, result);
  std::cout << "npu_moe_tutel_gates result2: " << result << std::endl;
  return result;
}

}  // namespace native
}  // namespace at_npu
