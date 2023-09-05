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

#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu {
namespace native {

using torch::autograd::AutogradContext;
using tensor_list = std::vector<at::Tensor>;

at::Tensor npu_moe_fast_forward(
    const at::Tensor& gates,
    const at::Tensor& indices,
    const at::Tensor& locations,
    const at::Tensor& reshaped,
    const at::Tensor& dispatched,
    int64_t  samples,
    int64_t  hidden,
    int64_t  capacity) {
  at::Tensor result = OpPreparation::ApplyTensor(dispatched);
  OpCommand cmd;
  cmd.Name("FastDispatcherFwd")
      .Input(gates)
      .Input(indices)
      .Input(locations)
      .Input(reshaped)
      .Output(result)
      .Attr("samples", samples)
      .Attr("hidden", hidden)
      .Attr("capacity", capacity)
      .Run();
  return result;
}

at::Tensor npu_moe_fast_data_backward(
    const at::Tensor& grad_reshaped,
    const at::Tensor& gates,
    const at::Tensor& indices,
    const at::Tensor& locations,
    const at::Tensor& dispatched,
    int64_t  samples,
    int64_t  hidden,
    int64_t  capacity) {
  at::Tensor result = OpPreparation::ApplyTensor(grad_reshaped);
  OpCommand cmd;
  cmd.Name("MoeFastCombineData")
      .Input(grad_reshaped)
      .Input(gates)
      .Input(indices)
      .Input(locations)
      .Input(dispatched)
      .Output(result)
      .Attr("samples", samples)
      .Attr("hidden", hidden)
      .Attr("capacity", capacity)
      .Run();
  return result;
}

at::Tensor npu_moe_fast_gate_backward(
    const at::Tensor& grad_gates,
    const at::Tensor& indices,
    const at::Tensor& locations,
    const at::Tensor& reshaped,
    const at::Tensor& dispatched,
    int64_t  samples,
    int64_t  hidden,
    int64_t  capacity) {
  at::Tensor result = OpPreparation::ApplyTensor(grad_gates);
  OpCommand cmd;
  cmd.Name("MoeFastCombineGate")
      .Input(grad_gates)
      .Input(indices)
      .Input(locations)
      .Input(reshaped)
      .Input(dispatched)
      .Output(result)
      .Attr("samples", samples)
      .Attr("hidden", hidden)
      .Attr("capacity", capacity)
      .Run();
  return result;
}

class NPUmoeFastFunction: public torch::autograd::Function<NPUmoeFastFunction> {
public:
  static at::Tensor forward(AutogradContext *ctx,
      const at::Tensor& gates,
      const at::Tensor& indices,
      const at::Tensor& locations,
      const at::Tensor& reshaped,
      const at::Tensor& dispatched,
      int64_t samples,
      int64_t hidden,
      int64_t capacity) {
    ctx->saved_data["samples"] = samples;
    ctx->saved_data["hidden"] = hidden;
    ctx->saved_data["capacity"] = capacity;
    auto result = npu_moe_fast_forward(gates, indices, locations, reshaped, dispatched, samples, hidden, capacity);
    ctx->save_for_backward({result, gates, indices, locations, reshaped, dispatched});
    return result;
  }

  static tensor_list backward(AutogradContext *ctx,
      tensor_list grad_outputs) {
    auto samples = ctx->saved_data["samples"].toInt();
    auto hidden = ctx->saved_data["hidden"].toInt();
    auto capacity = ctx->saved_data["capacity"].toInt();
    auto saved = ctx->get_saved_variables();
    auto result0 = saved[0];
    auto gates = saved[1];
    auto indices = saved[2];
    auto locations = saved[3];
    auto reshaped = saved[4];
    auto dispatched = saved[5];
    auto grad_reshape = npu_moe_fast_data_backward(
        grad_outputs[0], gates, indices, locations, dispatched, samples, hidden, capacity);
    auto grad_gates = npu_moe_fast_gate_backward(
        grad_outputs[1], indices, locations, reshaped, dispatched, samples, hidden, capacity);
    // todo
    tensor_list output = {grad_reshape, grad_gates, at::Tensor(), at::Tensor(), at::Tensor()};
    return output;
  }
};

at::Tensor NPUNativeFunctions::npu_moe_fast(
    const at::Tensor& gates,
    const at::Tensor& indices,
    const at::Tensor& locations,
    const at::Tensor& reshaped,
    const at::Tensor& dispatched,
    int64_t samples,
    int64_t hidden,
    int64_t capacity) {
  std::cout << "npu_moe_fast running " << std::endl;
  auto result = NPUmoeFastFunction::apply(gates, indices, locations, reshaped, dispatched, samples, hidden, capacity);
  return result;
}

}  // namespace native
}  // namespace at_npu
