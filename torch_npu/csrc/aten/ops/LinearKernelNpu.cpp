// Copyright (c) 2020 Huawei Technologies Co., Ltd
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

#include <torch/csrc/autograd/custom_function.h>
#include "torch_npu/csrc/core/npu/NpuVariables.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu {
namespace native {
using torch::autograd::Function;
using torch::autograd::AutogradContext;
using tensor_list = std::vector<at::Tensor>;

bool linear_checke_split_k(const at::Tensor &input, const at::Tensor &weight, const at::Tensor &bias,
                           bool transpose_x1, bool transpose_x2) {
  // representation layer => physical layer
  // linear: [m,k] @ [n,k] => [m,k] @ [n,k], trans_b=true
  // linear_dx: [m,n] @ [n,k] => [m,k] @ [k,n]
  // linear_dw: [m,n] @ [m,k] => [k,m] @ [k,n], trans_a=true
  if (bias.defined() || c10_npu::GetSocVersion() < c10_npu::SocVersion::Ascend910B1 ||
      !(input.dtype() == at::ScalarType::Half && weight.dtype() == at::ScalarType::Half) ||
      !(FormatHelper::GetFormat(input) == ACL_FORMAT_ND && FormatHelper::GetFormat(weight) == ACL_FORMAT_ND)) {
    return false;
  }

  int64_t m_dim = transpose_x1 ? input.size(1) : input.size(0);
  int64_t k_dim = transpose_x1 ? input.size(0) : input.size(1);
  int64_t n_dim = transpose_x2 ? weight.size(0) : weight.size(1);
  const static int64_t kSplitKTimes = 8;
  return k_dim >= kSplitKTimes * std::max(m_dim, n_dim);
}

bool linear_check_transpose(const at::Tensor &input, const at::Tensor &weight, bool &transpose_x1, bool &transpose_x2) {
  const static int64_t kInnerAxisMaxLimit = 65535;
  int64_t m_dim = transpose_x1 ? input.size(1) : input.size(0);
  int64_t k_dim = transpose_x1 ? input.size(0) : input.size(1);
  int64_t n_dim = transpose_x2 ? weight.size(0) : weight.size(1);
  int64_t input_inner_axis = k_dim;
  int64_t input_outer_axis = m_dim;
  int64_t weight_inner_axis = k_dim;
  int64_t weight_outer_axis = n_dim;
  if (transpose_x1) {
    input_inner_axis = m_dim;
    input_outer_axis = k_dim;
  }
  if (transpose_x2) {
    weight_inner_axis = n_dim;
    weight_outer_axis = k_dim;
  }
  return input_inner_axis > kInnerAxisMaxLimit && input_outer_axis <= kInnerAxisMaxLimit &&
         weight_inner_axis > kInnerAxisMaxLimit && weight_outer_axis <= kInnerAxisMaxLimit;
}

void linear_insert_input_transpose(at::Tensor &tensor, bool &is_tensor_trans) {
  tensor = tensor.transpose(-1, -2).clone();
  is_tensor_trans = !is_tensor_trans;
}

bool linear_check_nd_to_nz_on_the_fly(const at::Tensor &input, const at::Tensor &weight, bool transpose_x1,
                                      bool transpose_x2) {
  const static int64_t kInnerAxisMinBytes = 256;
  const static int64_t kInnerAxisMaxLimit = 65535;
  int64_t m_dim = transpose_x1 ? input.size(1) : input.size(0);
  int64_t k_dim = transpose_x1 ? input.size(0) : input.size(1);
  int64_t n_dim = transpose_x2 ? weight.size(0) : weight.size(1);
  int64_t input_inner_axis = k_dim;
  int64_t input_outer_axis = m_dim;
  int64_t weight_inner_axis = k_dim;
  int64_t weight_outer_axis = n_dim;
  if (transpose_x1) {
    input_inner_axis = m_dim;
    input_outer_axis = k_dim;
  }
  if (transpose_x2) {
    weight_inner_axis = n_dim;
    weight_outer_axis = k_dim;
  }
  int64_t data_type = elementSize(input.scalar_type());
  if (input_outer_axis > kInnerAxisMaxLimit && input_inner_axis * data_type < kInnerAxisMinBytes &&
      bool((input_inner_axis * data_type) & 0x1F)) {
    return false;
  }
  if (weight_outer_axis > kInnerAxisMaxLimit && weight_inner_axis * data_type < kInnerAxisMinBytes &&
      bool((weight_inner_axis * data_type) & 0x1F)) {
    return false;
  }
  return !(input_inner_axis > kInnerAxisMaxLimit && input_outer_axis > kInnerAxisMaxLimit ||
           weight_inner_axis > kInnerAxisMaxLimit && weight_outer_axis > kInnerAxisMaxLimit);
}

at::Tensor linear_npu(const at::Tensor &input, const at::Tensor &weight, const c10::optional<at::Tensor> &bias_opt) {
  const at::Tensor &bias = c10::value_or_else(bias_opt, [] { return at::Tensor(); });
  c10::SmallVector<int64_t, SIZE> output_size = {input.size(0), weight.size(0)};
  at::Tensor output;
  bool transpose_x1 = false;
  bool transpose_x2 = true;
  bool split_k = linear_checke_split_k(input, weight, bias, transpose_x1, transpose_x2);
  if (split_k) {
    output = OpPreparation::ApplyTensorWithFormat(output_size, input.options().dtype(at::ScalarType::Float),
                                                  FormatHelper::GetFormat(input));
  } else {
    output = OpPreparation::ApplyTensor(input, output_size);
  }
  bool is_transpose_input = CalcuOpUtil::IsTransposeInnerAxis(input);
  bool is_transpose_weight = CalcuOpUtil::IsTransposeInnerAxis(weight);
  if (is_transpose_input && is_transpose_weight && !linear_check_transpose(input, weight, transpose_x1, transpose_x2)) {
    is_transpose_input = !is_transpose_input;
    is_transpose_weight = !is_transpose_weight;
  }
  at::Tensor final_input;
  at::Tensor final_weight;
  if (is_transpose_input) {
    linear_insert_input_transpose(final_input, transpose_x1);
  }
  if (is_transpose_weight) {
    linear_insert_input_transpose(final_weight, transpose_x2);
  }

  int64_t offset_x = 0;
  OpCommand cmd;
  cmd.Name("MatMulV2").Input(final_input).Input(final_weight);
  if (bias.defined()) {
    cmd.Input(bias);
  }
  cmd.Output(output)
      .Attr("transpose_x1", transpose_x1)
      .Attr("transpose_x2", transpose_x2)
      .Attr("offset_x", offset_x)
      .Run();

  output = split_k ? NPUNativeFunctions::npu_dtype_cast(output, at::ScalarType::Half) : output;
  return output;
}

void linear_backward_out_npu(at::Tensor &result, const at::Tensor &input, const at::Tensor &weight, bool transpose_x1,
                             bool transpose_x2) {
  bool is_transpose_input = CalcuOpUtil::IsTransposeInnerAxis(input);
  bool is_transpose_weight = CalcuOpUtil::IsTransposeInnerAxis(weight);
  if (is_transpose_input && is_transpose_weight && !linear_check_transpose(input, weight, transpose_x1, transpose_x2)) {
    is_transpose_input = !is_transpose_input;
    is_transpose_weight = !is_transpose_weight;
  }
  at::Tensor final_input;
  at::Tensor final_weight;
  if (is_transpose_input) {
    linear_insert_input_transpose(final_input, transpose_x1);
  }
  if (is_transpose_weight) {
    linear_insert_input_transpose(final_weight, transpose_x2);
  }
  int64_t offset_x = 0;
  OpCommand cmd;
  cmd.Name("MatMulV2")
      .Input(final_input)
      .Input(final_weight)
      .Output(result)
      .Attr("transpose_x1", transpose_x1)
      .Attr("transpose_x2", transpose_x2)
      .Attr("offset_x", offset_x)
      .Run();
}

tuple<at::Tensor, at::Tensor> NPUNativeFunctions::npu_linear_backward(const at::Tensor &grad, const at::Tensor &input,
                                                                      const at::Tensor &weight) {
  c10::SmallVector<int64_t, SIZE> input_grad_output_size = {grad.size(0), weight.size(1)};
  c10::SmallVector<int64_t, SIZE> weight_grad_output_size = {grad.size(1), input.size(1)};
  at::Tensor input_grad;
  at::Tensor weight_grad;
  bool split_k_dx = linear_checke_split_k(grad, weight, at::Tensor(), false, false);
  bool split_k_dw = linear_checke_split_k(grad, input, at::Tensor(), true, false);
  if (split_k_dx) {
    input_grad = OpPreparation::ApplyTensorWithFormat(
        input_grad_output_size, input.options().dtype(at::ScalarType::Float), FormatHelper::GetFormat(input));
  } else {
    input_grad = OpPreparation::ApplyTensor(input, input_grad_output_size);
  }
  if (split_k_dw) {
    weight_grad = OpPreparation::ApplyTensorWithFormat(
        input_grad_output_size, weight.options().dtype(at::ScalarType::Float), FormatHelper::GetFormat(weight));
  } else {
    weight_grad = OpPreparation::ApplyTensor(weight, weight_grad_output_size);
  }

  at::Tensor grad_format_cast =
      CalcuOpUtil::GetTensorNpuFormat(grad) == CalcuOpUtil::GetTensorNpuFormat(weight)
          ? grad
          : OpPreparation::ApplyTensorWithFormat(grad.sizes(), grad.options(), CalcuOpUtil::GetTensorNpuFormat(weight));
  linear_backward_out_npu(input_grad, grad_format_cast, weight, false, false);
  linear_backward_out_npu(weight_grad, grad_format_cast, input, true, false);
  input_grad = split_k_dx ? NPUNativeFunctions::npu_dtype_cast(input_grad, at::ScalarType::Half) : input_grad;
  weight_grad = split_k_dw ? NPUNativeFunctions::npu_dtype_cast(input_grad, at::ScalarType::Half) : weight_grad;

  return std::tie(input_grad, weight_grad);
}

class NPULinearFunction : public torch::autograd::Function<NPULinearFunction> {
 public:
  static at::Tensor forward(AutogradContext *ctx, const at::Tensor &input, const at::Tensor &weight,
                            const c10::optional<at::Tensor> &bias_opt) {
    ctx->saved_data["bias_has_value"] = (bias_opt.has_value() == true) ? bias_opt.value().requires_grad() : false;

    at::AutoNonVariableTypeMode g;
    ctx->save_for_backward({input, weight});
    return linear_npu(input, weight, bias_opt);
  }

  static tensor_list backward(AutogradContext *ctx, tensor_list grad_outputs) {
    auto bias_has_value = ctx->saved_data["bias_has_value"].toBool();
    auto saved = ctx->get_saved_variables();
    auto input = saved[0];
    auto weight = saved[1];

    tuple<at::Tensor, at::Tensor> result = NPUNativeFunctions::npu_linear_backward(grad_outputs[0], input, weight);

    tensor_list output;
    if (bias_has_value) {
      output = {std::get<0>(result), std::get<1>(result), grad_outputs[0]};
    } else {
      output = {std::get<0>(result), std::get<1>(result), at::Tensor()};
    }
    return output;
  }
};

at::Tensor NPUNativeFunctions::npu_linear(const at::Tensor& input,
    const at::Tensor& weight,
    const c10::optional<at::Tensor>& bias_opt) {
  auto is_aligin = [&]() {
    return (!(static_cast<uint64_t>(input.size(0)) & 0xF)) && (!(static_cast<uint64_t>(input.size(1)) & 0xF)) &&
           (!(static_cast<uint64_t>(weight.size(0) & 0xF))) && (!(static_cast<uint64_t>(weight.size(1) & 0xF)));
  };
  static auto mm_bmm_nd = !env::CheckMmBmmNDDisable();
  static bool is_support_nd_out = c10_npu::GetSocVersion() >= c10_npu::SocVersion::Ascend910B1;
  at::Tensor input_cast = (FormatHelper::IsBaseFormatType(input) && mm_bmm_nd &&
                           ((is_support_nd_out && linear_check_nd_to_nz_on_the_fly(input, weight, false, true)) ||
                            (!is_support_nd_out && is_aligin())))
                              ? input
                              : NPUNativeFunctions::npu_format_cast(input, ACL_FORMAT_FRACTAL_NZ);
  return NPULinearFunction::apply(input_cast, weight, bias_opt);
}

} // namespace native
} // namespace at_npu