// Copyright (c) 2020, Huawei Technologies.All rights reserved.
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
using torch::autograd::Function;
using tensor_list = std::vector<at::Tensor>;

std::tuple<at::Tensor, at::Tensor, at::Tensor> flash_npu_attention_impl(const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& dim_mask,
    const at::Tensor& attn_mask,
    const at::Tensor& dropout_mask,
    at::Tensor& y_output,
    at::Tensor& l_output,
    at::Tensor& m_output) {
  OpCommand cmd;
  cmd.Name("FlashAttention")
    .Input(q)
    .Input(k)
    .Input(v)
    .Input(dim_mask)
    .Input(attn_mask)
    .Input(dropout_mask)
    .Output(y_output)
    .Output(l_output)
    .Output(m_output)
    .Run();
  return std::tie(y_output, l_output, m_output);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> flash_attention_backward_npu_nocheck(const at::Tensor& grad_output, const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& dim_mask,
    const at::Tensor& attn_mask,
    const at::Tensor& dropout_mask,
    const at::Tensor& y_output,
    const at::Tensor& l_output,
    const at::Tensor& m_output,
    at::Tensor& dq,
    at::Tensor& dk,
    at::Tensor& dv) {
  OpCommand cmd;
  cmd.Name("FlashAttentionGrad")
      .Input(q)
      .Input(k)
      .Input(v)
      .Input(y_output)
      .Input(grad_output)
      .Input(l_output)
      .Input(m_output)
      .Input(dim_mask)
      .Input(attn_mask)
      .Input(dropout_mask)
      .Output(dq)
      .Output(dk)
      .Output(dv)
      .Run();
  return std::tie(dq, dk, dv);
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> flash_npu_attention_backward_impl(const at::Tensor& grad_output, const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& dim_mask,
    const at::Tensor& attn_mask,
    const at::Tensor& dropout_mask,
    const at::Tensor& y_output,
    const at::Tensor& l_output,
    const at::Tensor& m_output) {
  at::Tensor dq = OpPreparation::ApplyTensor(q);
  at::Tensor dk = OpPreparation::ApplyTensor(k);
  at::Tensor dv = OpPreparation::ApplyTensor(v);

  flash_attention_backward_npu_nocheck(grad_output, q, k, v, dim_mask, attn_mask, dropout_mask,
    y_output, l_output, m_output, dq, dk, dv);
  return std::tie(dq, dk, dv);
}


class NPUFlashAttentionFunction : public torch::autograd::Function<NPUFlashAttentionFunction> {
public:
  static std::tuple<at::Tensor, at::Tensor, at::Tensor> forward(AutogradContext *ctx,
    const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& dim_mask,
    const at::Tensor& attn_mask,
    const at::Tensor& dropout_mask) {
    auto output_size = flash_attention_infer_shape(q);
    at::Tensor y_output = OpPreparation::ApplyTensor(q);
    c10::SmallVector<int64_t, SIZE> l_output_shape = {q.size(0), q.size(1), q.size(2)};
    c10::SmallVector<int64_t, SIZE> m_output_shape = {q.size(0), q.size(1), q.size(2)};
    at::Tensor l_output = OpPreparation::ApplyTensor(q, l_output_shape);
    at::Tensor m_output = OpPreparation::ApplyTensor(q, m_output_shape);

    at::AutoNonVariableTypeMode g;
    flash_npu_attention_impl(q, k, v, dim_mask, attn_mask, dropout_mask, y_output, l_output, m_output);
    ctx->save_for_backward({q, k, v, dim_mask, attn_mask, dropout_mask, y_output, l_output, m_output});
    return std::tie(y_output, l_output, m_output);
  }

  static tensor_list backward(AutogradContext *ctx,
      tensor_list grad_outputs) {
    auto saved = ctx->get_saved_variables();
    auto q = saved[0];
    auto k = saved[1];
    auto v = saved[2];
    auto dim_mask = saved[3];
    auto attn_mask = saved[4];
    auto dropout_mask = saved[5];
    auto y_output = saved[6];
    auto l_output = saved[7];
    auto m_output = saved[8];

    auto grad_input = flash_npu_attention_backward_impl(grad_outputs[0], q, k, v, dim_mask, attn_mask,
      dropout_mask, y_output, l_output, m_output);
    tensor_list output = {
      std::get<0>(grad_input),
      std::get<1>(grad_input),
      std::get<2>(grad_input),
      at::Tensor(),
      at::Tensor(),
      at::Tensor(),
      at::Tensor(),
      at::Tensor(),
      at::Tensor(),
      at::Tensor(),
      at::Tensor(),
      at::Tensor()};
    return output;
  }
};

std::tuple<at::Tensor, at::Tensor, at::Tensor> NPUNativeFunctions::npu_flash_attention(const at::Tensor& q,
    const at::Tensor& k,
    const at::Tensor& v,
    const at::Tensor& dim_mask,
    const at::Tensor& attn_mask,
    const at::Tensor& dropout_mask) {
  return NPUFlashAttentionFunction::apply(q, k, v, dim_mask, attn_mask, dropout_mask);
}

} // namespace native
} // namespace at_npu
