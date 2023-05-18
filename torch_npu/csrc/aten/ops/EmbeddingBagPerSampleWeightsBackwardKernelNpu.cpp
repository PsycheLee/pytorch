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

at::Tensor &embedding_bag_per_sample_weights_backward_out_npu_nocheck(
    at::Tensor &result, const at::Tensor &grad, const at::Tensor &weight, 
    const at::Tensor &indices, const at::Tensor &offsets,
    const at::Tensor &offset2bag, int64_t mode) {


  string modeStr = "mean";
  if (mode == 0) {
    modeStr = "sum";
  } else if (mode == 1) {
    modeStr = "mean";
  } else {
    modeStr = "max";
  }


  OpCommand cmd;
  cmd.Name("EmbeddingBagPerSampleWeightGrad")
      .Input(grad)
      .Input(indices)
      .Input(offsets)
      .Input(offset2bag)
      .Input(weight)
      .Output(result)
      .Attr("mode", modeStr)
      .Run();

  return result;
}

at::Tensor NPUNativeFunctions::_embedding_bag_per_sample_weights_backward(
    const at::Tensor &grad, const at::Tensor &weight,
    const at::Tensor &indices, const at::Tensor &offsets, 
    const at::Tensor &offset2bag, int64_t mode) {
  
  // calculate the output size
  c10::SmallVector<int64_t, SIZE> outputSize = {};
  if (indices.dim() == 1) {
    outputSize = {indices.size(0)};
  } else {
    outputSize = {indices.size(0), indices.size(1)};
  }
  
  // construct the output tensor of the NPU
  at::Tensor result = OpPreparation::ApplyTensor(grad, outputSize);

  // calculate the output resugt of the NPU
  embedding_bag_per_sample_weights_backward_out_npu_nocheck(
      result, grad, weight, indices, offsets, offset2bag, mode);

  return result;
}
} // namespace native
} // namespace at_npu
