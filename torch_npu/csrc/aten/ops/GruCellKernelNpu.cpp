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
using torch::autograd::Function;
using torch::autograd::AutogradContext;
using tensor_list = std::vector<at::Tensor>;

std::vector<at::Tensor> gru_cell_npu_impl(
    const at::Tensor& input,
    const at::Tensor& hx,
    const at::Tensor& weight_input,
    const at::Tensor& weight_hidden,
    const at::Tensor& bias_input,
    const at::Tensor& bias_hidden) {
  int64_t num_step = input.size(0);
  int64_t batch_size = input.size(1);
  int64_t hidden_size = bias_input.size(0) / 3;
  c10::SmallVector<int64_t, SIZE> output_size = {num_step, batch_size, hidden_size};
  int64_t npu_format = ACL_FORMAT_FRACTAL_NZ;

  at::Tensor output_y = OpPreparation::ApplyTensorWithFormat(
      output_size,
      bias_input.options(),
      npu_format);
  at::Tensor output_h = OpPreparation::ApplyTensorWithFormat(
      output_size,
      bias_input.options(),
      ACL_FORMAT_ND);
  at::Tensor output_updata = OpPreparation::ApplyTensorWithFormat(
      output_size,
      bias_input.options(),
      npu_format);
  at::Tensor output_reset = OpPreparation::ApplyTensorWithFormat(
      output_size,
      bias_input.options(),
      npu_format);
  at::Tensor output_new = OpPreparation::ApplyTensorWithFormat(
      output_size,
      bias_input.options(),
      npu_format);
  at::Tensor hidden_new = OpPreparation::ApplyTensorWithFormat(
      output_size,
      bias_input.options(),
      npu_format);

  OpCommand cmd;
  cmd.Name("DynamicGRUV2")
      .Input(input)
      .Input(weight_input)
      .Input(weight_hidden)
      .Input(bias_input)
      .Input(bias_hidden)
      .Input()
      .Input(hx)
      .Output(output_y)
      .Output(output_h)
      .Output(output_updata)
      .Output(output_reset)
      .Output(output_new)
      .Output(hidden_new)
      .Attr("direction", (string)"UNIDIRECTIONAL")
      .Attr("cell_depth", (int64_t)1)
      .Attr("keep_prob", (float)1.0)
      .Attr("cell_clip", (float)-1.0)
      .Attr("num_proj", (int64_t)0)
      .Attr("time_major", true)
      .Attr("activation", (string)"tanh")
      .Attr("gate_order", (string)"rzh")
      .Attr("reset_after", true)
      .Attr("is_training", true)
      .Run();
  tensor_list results = {output_y, output_h, output_updata, output_reset, output_new, hidden_new};
  return results;
}

std::vector<at::Tensor> NPUNativeFunctions::npu_gru_cell_backward(
    const c10::optional<at::Tensor>& grady_opt,
    const c10::optional<at::Tensor>& gradh_opt,
    const at::Tensor& input,
    const at::Tensor& weight_input,
    const at::Tensor& weight_hidden,
    const at::Tensor& bias_input,
    const at::Tensor& bias_hidden,
    const at::Tensor& init_h,
    const at::Tensor& output_y,
    const at::Tensor& output_h,
    const at::Tensor& output_updata,
    const at::Tensor& output_reset,
    const at::Tensor& output_new,
    const at::Tensor& hidden_new) {
  const at::Tensor& grady = c10::value_or_else(grady_opt, [] {return at::Tensor();});
  const at::Tensor& gradh = c10::value_or_else(gradh_opt, [] {return at::Tensor();});
  auto grad_y = grady.defined() ? grady :
      OpPreparation::ApplyTensorWithFormat(output_y.sizes(), output_y.options(), ACL_FORMAT_FRACTAL_NZ).mul(0);
  auto grad_h = gradh.defined() ? gradh[input.size(0) - 1] :
      OpPreparation::ApplyTensorWithFormat(init_h.sizes(), output_h.options(), ACL_FORMAT_FRACTAL_NZ).mul(0);

  at::Tensor mask = at::zeros({}, input.options().dtype(at::kByte)); // uint8
  at::Tensor seq_lengths = at::zeros({}, input.options());

  int64_t npu_format = ACL_FORMAT_ND;
  at::Tensor grad_w_input = OpPreparation::ApplyTensorWithFormat(weight_input.sizes(), input.options(), npu_format);
  at::Tensor grad_w_hidden = OpPreparation::ApplyTensorWithFormat(weight_hidden.sizes(), input.options(), npu_format);
  at::Tensor grad_x = OpPreparation::ApplyTensorWithFormat(input.sizes(), input.options(), npu_format);
  at::Tensor grad_b_input = OpPreparation::ApplyTensorWithFormat(bias_input.sizes(), input.options(), npu_format);
  at::Tensor grad_b_hidden = OpPreparation::ApplyTensorWithFormat(bias_hidden.sizes(), input.options(), npu_format);
  at::Tensor grad_h_prev = OpPreparation::ApplyTensorWithFormat(init_h.sizes(), input.options(), npu_format);

  OpCommand cmd;
  cmd.Name("DynamicGRUV2Grad")
      .Input(input)
      .Input(weight_input)
      .Input(weight_hidden)
      .Input(output_y)
      .Input(init_h)
      .Input(output_h)
      .Input(grad_y)
      .Input(grad_h)
      .Input(output_updata)
      .Input(output_reset)
      .Input(output_new)
      .Input(hidden_new)
      .Input(seq_lengths)
      .Input(mask)
      .Output(grad_w_input)
      .Output(grad_w_hidden)
      .Output(grad_b_input)
      .Output(grad_b_hidden)
      .Output(grad_x)
      .Output(grad_h_prev)
      .Attr("direction", (string) "UNIDIRECTIONAL")
      .Attr("cell_depth", (int64_t)1)
      .Attr("keep_prob", (float)1.0)
      .Attr("cell_clip", (float)-1.0)
      .Attr("num_proj", (int64_t)0)
      .Attr("time_major", (bool)true)
      .Attr("bias_type", (string) "no_bias")
      .Attr("gate_order", (string) "rzh")
      .Attr("reset_after", (bool)true)
      .Run();
  tensor_list results = {grad_x, grad_h_prev, grad_w_input, grad_w_hidden, grad_b_input, grad_b_hidden};
  return results;
}

class NPUGruCellFunction : public torch::autograd::Function<NPUGruCellFunction> {
public:
  static tensor_list forward(
      AutogradContext *ctx,
      const at::Tensor& input,
      const at::Tensor& hx,
      const at::Tensor& w_ih,
      const at::Tensor& w_hh,
      const c10::optional<at::Tensor>& b_ih_opt,
      const c10::optional<at::Tensor>& b_hh_opt) {
  at::AutoNonVariableTypeMode g;
  const at::Tensor& b_ih_t = c10::value_or_else(b_ih_opt, [] {return at::Tensor();});
  const at::Tensor& b_hh_t = c10::value_or_else(b_hh_opt, [] {return at::Tensor();});
  auto b_ih = b_ih_t.defined() ? b_ih_t.to(input.dtype()) :
      OpPreparation::ApplyTensorWithFormat(w_ih.size(1), input.options(), ACL_FORMAT_FRACTAL_NZ).mul(0);
  auto b_hh = b_hh_t.defined() ? b_hh_t.to(input.dtype()) :
      OpPreparation::ApplyTensorWithFormat(w_hh.size(1), input.options(), ACL_FORMAT_FRACTAL_NZ).mul(0);

  auto results = gru_cell_npu_impl(input, hx, w_ih, w_hh, b_ih, b_hh);

  auto result0 = results[0];
  auto result1 = results[1];
  auto result2 = results[2];
  auto result3 = results[3];
  auto result4 = results[4];
  auto result5 = results[5];

  ctx->save_for_backward({
      w_ih,
      w_hh,
      input,
      b_ih,
      b_hh,
      hx,
      result0,
      result1,
      result2,
      result3,
      result4,
      result5});
  return results;}

  static tensor_list backward(
      AutogradContext *ctx,
      tensor_list grad_outputs) {
  auto saved = ctx->get_saved_variables();
  auto w_ih = saved[0];
  auto w_hh = saved[1];
  auto input = saved[2];
  auto b_ih = saved[3];
  auto b_hh = saved[4];
  auto hx = saved[5];
  auto result0 = saved[6];
  auto result1 = saved[7];
  auto result2 = saved[8];
  auto result3 = saved[9];
  auto result4 = saved[10];
  auto result5 = saved[11];

  tensor_list result = NPUNativeFunctions::npu_gru_cell_backward(
      grad_outputs[0],
      grad_outputs[1],
      input,
      w_ih,
      w_hh,
      b_ih,
      b_hh,
      hx,
      result0,
      result1,
      result2,
      result3,
      result4,
      result5);

    tensor_list outputlist = {
      result[0],
      result[1],
      result[2],
      result[3],
      result[4],
      result[5]};
  return outputlist;
}
};

std::vector<at::Tensor> NPUNativeFunctions::npu_gru_cell(
    const at::Tensor& input,
    const at::Tensor& hx,
    const at::Tensor& w_ih,
    const at::Tensor& w_hh,
    const c10::optional<at::Tensor>& b_ih_opt,
    const c10::optional<at::Tensor>& b_hh_opt) {
  return NPUGruCellFunction::apply(input, hx, w_ih, w_hh, b_ih_opt, b_hh_opt);
}

at::Tensor NPUNativeFunctions::gru_cell(
    const at::Tensor& input,
    const at::Tensor& hx,
    const at::Tensor& w_ih,
    const at::Tensor& w_hh,
    const c10::optional<at::Tensor>& b_ih_opt,
    const c10::optional<at::Tensor>& b_hh_opt) {
  auto input_ = input.unsqueeze(0);
  at::Tensor weight_ih = w_ih.t().to(input.dtype());
  at::Tensor weight_hh = w_hh.t().to(input.dtype());
  auto results = NPUNativeFunctions::npu_gru_cell(input_, hx, weight_ih, weight_hh, b_ih_opt, b_hh_opt);

  auto res = results[1].squeeze(0);
  return res;
}
}
} // namespace at_npu
