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

#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"

namespace at_npu {
namespace native {

at::Tensor &embedding_bag_dense_backward_out_npu_nocheck(
    at::Tensor &result, const at::Tensor &grad, const at::Tensor &indices,
    const at::Tensor &offsets, const at::Tensor &offset2bag,
    const at::Tensor &bag_size, const at::Tensor &maximum_indices,
    int64_t num_weights, bool scale_grad_by_freq, int64_t mode,
    const c10::optional<at::Tensor> &per_sample_weights_opt) {

  const at::Tensor &per_sample_weights =
      c10::value_or_else(per_sample_weights_opt, [] { return at::Tensor(); });
  at::Tensor psw_tensor = per_sample_weights;
  if (!per_sample_weights.defined()) {
    psw_tensor = at::ones(indices.sizes(), grad.options());
  }

  string modeStr = "mean";
  if (mode == 0) {
    modeStr = "sum";
  } else if (mode == 1) {
    modeStr = "mean";
  } else {
    modeStr = "max";
  }

  OpCommand cmd;
  cmd.Name("EmbeddingBagDenseGrad")
      .Input(grad)
      .Input(indices)
      .Input(offsets)
      .Input(offset2bag)
      .Input(psw_tensor)
      .Input(bag_size)
      .Input(maximum_indices)
      .Output(result)
      .Attr("scale_grad_by_freq", scale_grad_by_freq)
      .Attr("mode", modeStr)
      .Attr("num_weights", num_weights)
      .Run();

  return result;
}

at::Tensor NPUNativeFunctions::_embedding_bag_dense_backward(
    const at::Tensor &grad, const at::Tensor &indices,
    const at::Tensor &offsets, const at::Tensor &offset2bag,
    const at::Tensor &bag_size, const at::Tensor &maximum_indices,
    int64_t num_weights, bool scale_grad_by_freq, int64_t mode,
    const c10::optional<at::Tensor> &per_sample_weights) {

  // calculate the output size
  auto outputSize = {num_weights, grad.size(1)};

  // construct the output tensor of the NPU
  at::Tensor result = OpPreparation::ApplyTensor(grad, outputSize);

  // calculate the output resugt of the NPU
  embedding_bag_dense_backward_out_npu_nocheck(
      result, grad, indices, offsets, offset2bag, bag_size, maximum_indices,
      num_weights, scale_grad_by_freq, mode, per_sample_weights);

  return result;
}
} // namespace native
} // namespace at_npu
