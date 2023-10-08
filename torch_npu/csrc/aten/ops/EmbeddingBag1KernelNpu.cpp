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

at::Tensor& embedding_bag_out_npu_nocheck(
    at::Tensor &result, const at::Tensor &weight,
    const at::Tensor &indices,
    const at::Tensor &offsets, bool scale_grad_by_freq,
    int64_t mode, bool sparse,
    const c10::optional<at::Tensor> &per_sample_weights,
    bool include_last_offset) {

  // check whether per_sample_weights is empty
  // If it is empty, set it to a tensor with all 1s
  const at::Tensor &per_sample_weights =
      c10::value_or_else(per_sample_weights_opt, [] { return at::Tensor(); });
  at::Tensor psw_tensor = per_sample_weights;
  if (!per_sample_weights.defined()) {
    // set it to a tensor with all 1s
    psw_tensor = at::ones(indices.sizes(), indices.options());
  }

  // convert mode to string
  string modeStr = "mean";
  if (mode == 0) {
    modeStr = "sum";
  } else if (mode == 1) {
    modeStr = "mean";
  } else {
    modeStr = "max";
  }

  OpCommand cmd;
  cmd.Name("EmbeddingBag")
      .Input(weight)
      .Input(indices)
      .Input(offsets)
      .Input(psw_tensor)
      .Output(result)
      .Attr("mode",modeStr)
      .Attr("scale_grad_by_freq", scale_grad_by_freq)
      .Attr("sparse", sparse)
      .Attr("include_last_offset", include_last_offset)
      .Run();
  
  return result;
}

tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> NPUNativeFunctions::_embedding_bag(
    const at::Tensor &weight, const at::Tensor &indices,
    const at::Tensor &offsets, bool scale_grad_by_freq,
    int64_t mode, bool sparse,
    const c10::optional<at::Tensor> &per_sample_weights,
    bool include_last_offset) {

  // calculate the output size
  c10::SmallVector<int64_t, SIZE> outputSize = {};
  if (indices.dim() == 1) {
    if (include_last_offset) {
      outputSize = {offsets.size(0) - 1, weight.size(1)};
    } else {
      outputSize = {offsets.size(0), weight.size(1)};
    }
  } else {
    if (include_last_offset) {
      outputSize = {indices.size(0) - 1, weight.size(1)};
    } else {
      outputSize = {indices.size(0), weight.size(1)};
    }
    
  }

  // construct the output tensor of the NPU
  at::Tensor result = OpPreparation::ApplyTensor(weight, outputSize);

  // calculate the output result of the NPU
  embedding_bag_out_npu_nocheck(
      result, weight, indices, offsets, scale_grad_by_freq, mode,
      sparse, per_sample_weights, include_last_offset);

  return std::tie(result, result, result, result);
}

tuple<at::Tensor, at::Tensor, at::Tensor, at::Tensor> NPUNativeFunctions::_embedding_bag_forward_only(
    const at::Tensor& weight,
    const at::Tensor& indices,
    const at::Tensor& offsets,
    bool scale_grad_by_freq,
    int64_t mode,
    bool sparse,
    const c10::optional<at::Tensor>& per_sample_weights_opt,
    bool include_last_offset) {
  return _embedding_bag(
      weight, indices, offsets, scale_grad_by_freq, mode,
      sparse, per_sample_weights_opt, include_last_offset);
}

} // namespace native
} // namespace at_npu
