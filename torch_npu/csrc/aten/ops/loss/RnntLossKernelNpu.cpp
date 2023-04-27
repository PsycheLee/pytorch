// Copyright (c) 2023 Huawei Technologies Co., Ltd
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
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu {
namespace native {
tuple<at::Tensor, at::Tensor> NPUNativeFunctions::npu_rnnt_loss(const at::Tensor& acts, 
                                                                const at::Tensor& labels,
                                                                const at::Tensor& input_lengths, 
                                                                const at::Tensor& label_lengths, 
                                                                int64_t blank_label) {
  TORCH_CHECK(acts.dtype() == at::kFloat, "rnnt_loss input0 acts only supported Float32, but got", acts.dtype());
  TORCH_CHECK(labels.dtype() == at::kInt, "rnnt_loss input1 labels only supported Int32, but got", labels.dtype());
  TORCH_CHECK(input_lengths.dtype() == at::kInt, "rnnt_loss input2 input_lengths only supported Int32, but got", input_lengths.dtype());
  TORCH_CHECK(label_lengths.dtype() == at::kInt, "rnnt_loss input3 label_lengths only supported Int32, but got", label_lengths.dtype());

  at::Tensor costs = OpPreparation::ApplyTensor({acts.size(0)}, acts.options(), acts);
  at::Tensor grads = OpPreparation::ApplyTensor(acts);

  OpCommand cmd;
  cmd.Name("RNNTLoss")
      .Input(acts)
      .Input(labels)
      .Input(input_lengths)
      .Input(label_lengths)
      .Output(costs)
      .Output(grads)
      .Attr("blank_label", blank_label)
      .Run();

  return std::tie(costs, grads);
}
}  // namespace native
}  // namespace at_npu
