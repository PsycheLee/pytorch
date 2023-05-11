// Copyright (c) 2023 Huawei Technologies Co., Ltd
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

#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/aten/NPUGeneratorImpl.h"
#include "torch_npu/csrc/core/npu/SecondaryStreamGuard.h"
#include "torch_npu/csrc/framework/utils/KernelNpuOutputSize.h"


namespace at_npu {
namespace native {
using torch::autograd::Function;
using torch::autograd::AutogradContext;
using tensor_list = std::vector<at::Tensor>;

tuple<c10::SmallVector<int64_t, SIZE>, c10::SmallVector<int64_t, SIZE>, c10::SmallVector<int64_t, SIZE>,
      c10::SmallVector<int64_t, SIZE>, c10::SmallVector<int64_t, SIZE>> flash_attention_score_infer_shape(
    const at::Tensor& query_layer,
    c10::optional<at::Tensor>& value_layer) {
  // 输出的B,S,H
  c10::SmallVector<int64_t, SIZE> attention_score_output_shape = {
    query_layer.size(0), query_layer.size(2), query_layer.size(1) * query_layer.size(3)};
  // 输出 B,N,S,H/N
  c10::SmallVector<int64_t, SIZE> value_output_shape = {
    query_layer.size(0), query_layer.size(1), query_layer.size(2), query_layer.size(3)};
  // 输出 B,N,S,S
  c10::SmallVector<int64_t, SIZE> softmax_output_shape = {
    query_layer.size(0), query_layer.size(1), query_layer.size(2), query_layer.size(2)};
  // 输出 B,N,S,1
  c10::SmallVector<int64_t, SIZE> softmax_max_shape = {
    query_layer.size(0), query_layer.size(1), query_layer.size(2), 1};
  // 输出 B,N,S,H/N
  c10::SmallVector<int64_t, SIZE> softmax_sum_shape = {
    query_layer.size(0), query_layer.size(1), query_layer.size(2), query_layer.size(3)};

  if (value_layer.defined()) {
    if (query_layer.size(0) == 0) { // 非flash只输出一个softmax out
      return tuple<c10::SmallVector<int64_t, SIZE>, c10::SmallVector<int64_t, SIZE>, c10::SmallVector<int64_t, SIZE>,
      c10::SmallVector<int64_t, SIZE>, c10::SmallVector<int64_t, SIZE>>(
        attention_score_output_shape, {}, softmax_output_shape, {}, {});
    }
    return tuple<c10::SmallVector<int64_t, SIZE>, c10::SmallVector<int64_t, SIZE>, c10::SmallVector<int64_t, SIZE>,
      c10::SmallVector<int64_t, SIZE>, c10::SmallVector<int64_t, SIZE>>(
        attention_score_output_shape, {}, {}, softmax_max_shape, softmax_sum_shape);
  } else {
    if (query_layer.size(0) == 0) { // 非flash只输出一个softmax out
      return tuple<c10::SmallVector<int64_t, SIZE>, c10::SmallVector<int64_t, SIZE>, c10::SmallVector<int64_t, SIZE>,
      c10::SmallVector<int64_t, SIZE>, c10::SmallVector<int64_t, SIZE>>(
        attention_score_output_shape, value_output_shape, softmax_output_shape, {}, {});
    }
    return tuple<c10::SmallVector<int64_t, SIZE>, c10::SmallVector<int64_t, SIZE>, c10::SmallVector<int64_t, SIZE>,
      c10::SmallVector<int64_t, SIZE>, c10::SmallVector<int64_t, SIZE>>(
        attention_score_output_shape, value_output_shape, {}, softmax_max_shape, softmax_sum_shape);
  }
}
#if 0
vector<at::Tensor&> npu_flash_attention_score_impl(
    at::Tensor& attention_score,
    at::Tensor& value_out,
    at::Tensor& softmax_output,
    at::Tensor& softmax_max,
    at::Tensor& softmax_sum,
    const at::Tensor& query_layer,
    const at::Tensor& key_layer,
    c10::optional<at::Tensor>& value_layer_opt,
    c10::optional<at::Tensor>& ln_x_opt,
    c10::optional<at::Tensor>& kernel_value_opt,
    c10::optional<at::Tensor>& bias_opt,
    c10::optional<at::Tensor>& mask_opt,
    c10::optional<at::Tensor>& padding_mask_1_opt,
    c10::optional<at::Tensor>& padding_mask_2_opt,
    const at::Scalar& scale,
    double keep_prob,
    bool query_transpose,
    bool key_transpose,
    bool value_transpose
    bool mm_score_transpose_a,
    bool mm_score_transpose_b,
    at::IntArrayRef axes,
    bool optional_output_flag[5]) {
  OpCommand cmd;
  cmd.Name("FlashAttentionScore")
     .Input(query_layer, "query")
     .Input(key_layer, "key");
  if (value_layer_opt.defined()) {
    cmd.Input(value_layer_opt)
       .Attr("value_transpose", key_transpose);
  } else {
    cmd.Input(ln_x_opt)
       .Input(kernel_value_opt)
       .Attr("mm_transpose_a", mm_score_transpose_a)
       .Attr("mm_transpose_b", mm_score_transpose_b);
  }

  if (bias_opt.defined()) {
    cmd.Input(bias_opt, "bias");
  }
  if (mask_opt.defined()) {
    cmd.Input(mask_opt, "drop_mask");
  }
  if (padding_mask_1_opt.defined()) {
    cmd.Input(padding_mask_1_opt, "padding_mask_1");
  }
  if (padding_mask_2_opt.defined()) {
    cmd.Input(padding_mask_2_opt, "padding_mask_2");
  }
  cmd.Input(scale, at::kHalf)
    .Attr("keep_prob", (float)keep_prob)
    .Attr("query_transpose", query_transpose)
    .Attr("key_transpose", key_transpose)
    .Attr("softmax_axes", axes)
    .Attr("optional_output_flag", optional_output_flag);

  if () {
    cmd.Output(attention_score, "attention_score")
       .Output(softmax_output, "softmax_out")
       .Run();
    return std::tie(attention_score, softmax_output);
  } else if () {
    cmd.Output(attention_score)
       .Output(softmax_max)
       .Output(softmax_sum)
       .Run();
    return std::tie(attention_score, softmax_max, softmax_sum);
  } else if () {
    cmd.Output(attention_score)
       .Output(softmax_output)
       .Output(value_out)
       .Run();
    return std::tie(attention_score, value_out, softmax_output);
  } else {
    cmd.Output(attention_score)
       .Output(softmax_max)
       .Output(softmax_sum)
       .Output(value_out)
       .Run();
    return std::tie(attention_score, value_out, softmax_max, softmax_sum);
  }
}
#endif
tuple<at::Tensor&, at::Tensor&, at::Tensor&> npu_flash_attention_score_kernel(
    at::Tensor& attention_score,
    at::Tensor& softmax_max,
    at::Tensor& softmax_sum,
    const at::Tensor& query_layer,
    const at::Tensor& key_layer,
    c10::optional<at::Tensor>& value_layer_opt,
    c10::optional<at::Tensor>& mask_opt,
    c10::optional<at::Tensor>& padding_mask_1_opt,
    const at::Scalar& scale,
    float keep_prob,
    bool query_transpose,
    bool key_transpose,
    bool value_transpose,
    at::IntArrayRef axes
) {
  std::tuple<aclTensorDesc *, aclDataBuffer *> query_layer_acl = OpCmdHelper::CovertTensorToAclInput(query_layer, "");
  std::tuple<aclTensorDesc *, aclDataBuffer *> key_layer_acl = OpCmdHelper::CovertTensorToAclInput(key_layer, "");
  std::tuple<aclTensorDesc *, aclDataBuffer *> value_layer_acl = OpCmdHelper::CovertTensorToAclInput(value_layer, "");
  std::tuple<aclTensorDesc *, aclDataBuffer *> drop_mask_acl = OpCmdHelper::CovertTensorToAclInput(mask_opt, "");
  std::tuple<aclTensorDesc *, aclDataBuffer *> padding_mask_acl = OpCmdHelper::CovertTensorToAclInput(padding_mask_1_opt, "");
  std::tuple<aclTensorDesc *, aclDataBuffer *> scale_acl = OpCmdHelper::CovertScalarToAclInput(scale, at::ScalarType::Half);

  std::tuple<aclTensorDesc *, aclDataBuffer *> attention_score_acl = OpCmdHelper::CovertTensorToAclOutput(attention_score, "");
  std::tuple<aclTensorDesc *, aclDataBuffer *> softmax_max_acl = OpCmdHelper::CovertTensorToAclOutput(softmax_max, "");
  std::tuple<aclTensorDesc *, aclDataBuffer *> softmax_sum_acl = OpCmdHelper::CovertTensorToAclOutput(softmax_sum, "");

  size_t axes_size = 0;
  void* axes_acl = OpCmdHelper::CovertToAclAttrExt(axes, &axes_size);

  aclTensorDesc *query_layer_desc = std::get<0> query_layer_acl;
  aclDataBuffer *query_layer_buffer = std::get<1> query_layer_acl;
  aclTensorDesc *key_layer_desc = std::get<0> key_layer_acl;
  aclDataBuffer *key_layer_buffer = std::get<1> key_layer_acl;
  aclTensorDesc *value_layer_desc = std::get<0> value_layer_acl;
  aclDataBuffer *value_layer_buffer = std::get<1> value_layer_acl;
  aclTensorDesc *drop_mask_desc = std::get<0> drop_mask_acl;
  aclDataBuffer *drop_mask_buffer = std::get<1> drop_mask_acl;
  aclTensorDesc *padding_mask_desc = std::get<0> padding_mask_acl;
  aclDataBuffer *padding_mask_buffer = std::get<1> padding_mask_acl;
  aclTensorDesc *scale_desc = std::get<0> scale_acl;
  aclDataBuffer *scale_buffer = std::get<1> scale_acl;

  aclTensorDesc *attention_score_desc = std::get<0> attention_score_acl;
  aclDataBuffer *attention_score_buffer = std::get<1> attention_score_acl;
  aclTensorDesc *softmax_max_desc = std::get<0> softmax_max_acl;
  aclDataBuffer *softmax_max_buffer = std::get<1> softmax_max_acl;
  aclTensorDesc *softmax_sum_desc = std::get<0> softmax_sum_acl;
  aclDataBuffer *softmax_sum_buffer = std::get<1> softmax_sum_acl;

  void* handle = NULL;
  void* workspace_sizes = NULL;
  size_t workspace_num = 0;
  Aclnnop_flash_attention_score_run_for_workspace(
    query_layer_desc, query_layer_buffer,
    key_layer_desc, key_layer_buffer,
    value_layer_desc, value_layer_buffer,
    drop_mask_desc, drop_mask_buffer,
    padding_mask_desc, padding_mask_buffer,
    scale_desc, scale_buffer,
    attention_score_desc, attention_score_buffer,
    softmax_max_desc, softmax_max_buffer,
    softmax_sum_desc, softmax_sum_buffer,
    axes_acl, axes_size,
    &keep_prob, sizeof(float),
    &query_transpose, sizeof(bool),
    &key_transpose, sizeof(bool),
    &value_transpose, sizeof(bool),
    &workspace_sizes, &workspace_num,
    &handle
  );

  void *workspaces[workspace_num];
  for (int i = 0; i < workspace_num; i++) {
    auto workspace_tensor = at::empty({static_cast<int64_t>(workspace_sizes[i])},
                                      at::TensorOptions().device(at_npu::key::NativeDeviceType, -1).dtype(at::kByte));
    workspaces[i] = workspace_tensor.storage().data();
  }

  auto func = [handle, workspaces, workspace_num, acl_stream] () {
    Aclnnop_flash_attention_score_run_with_workspace(handle, acl_stream, workspaces, workspace_num);
      delete query_layer_desc;
      delete query_layer_buffer;
      delete key_layer_desc;
      delete key_layer_buffer;
      delete value_layer_desc;
      delete value_layer_buffer;
      delete drop_mask_desc;
      delete drop_mask_buffer;
      delete padding_mask_desc;
      delete padding_mask_buffer;
      delete scale_desc;
      delete scale_buffer;
      delete attention_score_desc;
      delete attention_score_buffer;
      delete softmax_max_desc;
      delete softmax_max_buffer;
      delete softmax_sum_desc;
      delete softmax_sum_buffer;
      delete axes_acl;
      for (int i = 0; i < workspace_num; i++) {
        delete workspaces[i];
      }
  }
  OpRunner run;
  run.Func(func).Call();
  return std::tie(attention_score, softmax_max, softmax_sum);
}


tuple<at::Tensor&, at::Tensor&> npu_flash_attention_score_kernel(
    at::Tensor& attention_score,
    at::Tensor& softmax_out,
    const at::Tensor& query_layer,
    const at::Tensor& key_layer,
    c10::optional<at::Tensor>& value_layer_opt,
    c10::optional<at::Tensor>& mask_opt,
    c10::optional<at::Tensor>& padding_mask_1_opt,
    const at::Scalar& scale,
    float keep_prob,
    bool query_transpose,
    bool key_transpose,
    bool value_transpose,
    at::IntArrayRef axes
) {
  std::tuple<aclTensorDesc *, aclDataBuffer *> query_layer_acl = OpCmdHelper::CovertTensorToAclInput(query_layer, "");
  std::tuple<aclTensorDesc *, aclDataBuffer *> key_layer_acl = OpCmdHelper::CovertTensorToAclInput(key_layer, "");
  std::tuple<aclTensorDesc *, aclDataBuffer *> value_layer_acl = OpCmdHelper::CovertTensorToAclInput(value_layer, "");
  std::tuple<aclTensorDesc *, aclDataBuffer *> drop_mask_acl = OpCmdHelper::CovertTensorToAclInput(mask_opt, "");
  std::tuple<aclTensorDesc *, aclDataBuffer *> padding_mask_acl = OpCmdHelper::CovertTensorToAclInput(padding_mask_1_opt, "");
  std::tuple<aclTensorDesc *, aclDataBuffer *> scale_acl = OpCmdHelper::CovertScalarToAclInput(scale, at::ScalarType::Half);

  std::tuple<aclTensorDesc *, aclDataBuffer *> attention_score_acl = OpCmdHelper::CovertTensorToAclOutput(attention_score, "");
  std::tuple<aclTensorDesc *, aclDataBuffer *> softmax_out_acl = OpCmdHelper::CovertTensorToAclOutput(softmax_out, "");

  size_t axes_size = 0;
  void* axes_acl = OpCmdHelper::CovertToAclAttrExt(axes, &axes_size);

  aclTensorDesc *query_layer_desc = std::get<0> query_layer_acl;
  aclDataBuffer *query_layer_buffer = std::get<1> query_layer_acl;
  aclTensorDesc *key_layer_desc = std::get<0> key_layer_acl;
  aclDataBuffer *key_layer_buffer = std::get<1> key_layer_acl;
  aclTensorDesc *value_layer_desc = std::get<0> value_layer_acl;
  aclDataBuffer *value_layer_buffer = std::get<1> value_layer_acl;
  aclTensorDesc *drop_mask_desc = std::get<0> drop_mask_acl;
  aclDataBuffer *drop_mask_buffer = std::get<1> drop_mask_acl;
  aclTensorDesc *padding_mask_desc = std::get<0> padding_mask_acl;
  aclDataBuffer *padding_mask_buffer = std::get<1> padding_mask_acl;
  aclTensorDesc *scale_desc = std::get<0> scale_acl;
  aclDataBuffer *scale_buffer = std::get<1> scale_acl;

  aclTensorDesc *attention_score_desc = std::get<0> attention_score_acl;
  aclDataBuffer *attention_score_buffer = std::get<1> attention_score_acl;
  aclTensorDesc *softmax_out_desc = std::get<0> softmax_out_acl;
  aclDataBuffer *softmax_out_buffer = std::get<1> softmax_out_acl;

  void* handle = NULL;
  void* workspace_sizes = NULL;
  size_t workspace_num = 0;
  Aclnnop_flash_attention_score_run_for_workspace(
    query_layer_desc, query_layer_buffer,
    key_layer_desc, key_layer_buffer,
    value_layer_desc, value_layer_buffer,
    drop_mask_desc, drop_mask_buffer,
    padding_mask_desc, padding_mask_buffer,
    scale_desc, scale_buffer,
    attention_score_desc, attention_score_buffer,
    softmax_out_desc, softmax_out_buffer,
    axes_acl, axes_size,
    &keep_prob, sizeof(float),
    &query_transpose, sizeof(bool),
    &key_transpose, sizeof(bool),
    &value_transpose, sizeof(bool),
    &workspace_sizes, &workspace_num,
    &handle
  );

  void *workspaces[workspace_num];
  for (int i = 0; i < workspace_num; i++) {
    auto workspace_tensor = at::empty({static_cast<int64_t>(workspace_sizes[i])},
                                      at::TensorOptions().device(at_npu::key::NativeDeviceType, -1).dtype(at::kByte));
    workspaces[i] = workspace_tensor.storage().data();
  }

  auto func = [handle, workspaces, workspace_num, acl_stream] () {
    Aclnnop_flash_attention_score_run_with_workspace(handle, acl_stream, workspaces, workspace_num);
      delete query_layer_desc;
      delete query_layer_buffer;
      delete key_layer_desc;
      delete key_layer_buffer;
      delete value_layer_desc;
      delete value_layer_buffer;
      delete drop_mask_desc;
      delete drop_mask_buffer;
      delete padding_mask_desc;
      delete padding_mask_buffer;
      delete scale_desc;
      delete scale_buffer;
      delete attention_score_desc;
      delete attention_score_buffer;
      delete softmax_out_desc;
      delete softmax_out_buffer;
      delete axes_acl;
      for (int i = 0; i < workspace_num; i++) {
        delete workspaces[i];
      }
  }
  OpRunner run;
  run.Func(func).Call();
  return std::tie(attention_score, softmax_out);
}

vector<at::Tensor&> npu_flash_attention_score_impl_fwd(
    at::Tensor& attention_score,
    at::Tensor& softmax_output,
    at::Tensor& softmax_max,
    at::Tensor& softmax_sum,
    const at::Tensor& query_layer,
    const at::Tensor& key_layer,
    c10::optional<at::Tensor>& value_layer_opt,
    c10::optional<at::Tensor>& mask_opt,
    c10::optional<at::Tensor>& padding_mask_1_opt,
    const at::Scalar& scale,
    double keep_prob,
    bool query_transpose,
    bool key_transpose,
    bool value_transpose
    at::IntArrayRef axes) {

    aclrtStream acl_stream = c10_npu::getCurrentNPUStreamNoWait();
    if (true) {
      return npu_flash_attention_score_kernel(attention_score, softmax_max, softmax_sum,
                                              query_layer, key_layer, value_layer_opt, mask_opt, padding_mask_1_opt,
                                              scale, keep_prob, query_transpose, key_transpose, value_transpose
                                              axes);
    } else {
      return npu_flash_attention_score_kernel(attention_score, softmax_output,
                                              query_layer, key_layer, value_layer_opt, mask_opt, padding_mask_1_opt,
                                              scale, keep_prob, query_transpose, key_transpose, value_transpose
                                              axes);
    }
}
#if 0
tuple<at::Tensor, at::Tensor, at::Tensor> NPUNativeFunctions::npu_flash_attention_score_backward(
    const at::Tensor& grad_output,
    const at::Tensor& softmax_output,
    const at::Tensor& query_layer,
    const at::Tensor& key_layer,
    const at::Tensor& value_layer,
    const at::Tensor& drop_mask,
    const at::Scalar& scale,
    double keep_prob,
    bool query_transpose,
    bool key_transpose,
    bool value_transpose,
    bool dx_transpose) {
  at::Tensor query_dx = OpPreparation::ApplyTensor(grad_output);
  at::Tensor key_dw = OpPreparation::ApplyTensor(grad_output);
  at::Tensor value_dw = OpPreparation::ApplyTensor(grad_output);
  at::Tensor grad_output_permute = grad_output.reshape(
      {query_layer.size(0), query_layer.size(2), query_layer.size(1), query_layer.size(3)}).permute({0, 2, 1, 3});
  OpCommand cmd;
  cmd.Name("AttentionScoreGrad")
      .Input(softmax_output)
      .Input(grad_output_permute)
      .Input(value_layer)
      .Input(key_layer)
      .Input(query_layer)
      .Input(scale, at::kHalf)
      .Input(drop_mask)
      .Output(value_dw)
      .Output(query_dx)
      .Output(key_dw)
      .Attr("keep_prob", (float)keep_prob)
      .Attr("query_transpose", query_transpose)
      .Attr("key_transpose", key_transpose)
      .Attr("value_transpose", value_transpose)
      .Attr("dx_transpose", dx_transpose)
      .Run();
  query_dx = query_dx.reshape({query_layer.size(0), query_layer.size(2), query_layer.size(1), query_layer.size(3)})
                     .permute({0, 2, 1, 3});
  key_dw = key_dw.reshape({query_layer.size(0), query_layer.size(2), query_layer.size(1), query_layer.size(3)})
                     .permute({0, 2, 1, 3});
  value_dw = value_dw.reshape({query_layer.size(0), query_layer.size(2), query_layer.size(1), query_layer.size(3)})
                     .permute({0, 2, 1, 3});
  return std::tie(query_dx, key_dw, value_dw);
}
#endif
void batch_matmul_impl(const at::Tensor& x1, const at::Tensor& x2, at::Tensor& y, bool adj_x1 = false,
                       bool adj_x2 = false) {
  OpCommand cmd;
  cmd.Name("BatchMatMul")
  .input(x1)
  .input(x2)
  .output(y)
  .Attr("adj_x1", adj_x1)
  .Attr("adj_x2", adj_x2)
  .Run();
  return;
}

void softmax_grad_impl(const at::Tensor& softmax, const at::Tensor& grad_softmax, at::Tensor& grad_x,
                       at::IntArrayRef axes) {
  OpCommand cmd;
  cmd.Name("SoftmaxGrad")
  .input(softmax)
  .input(grad_softmax)
  .output(grad_x)
  .Attr("axes", axes)
  .Run();
  return;
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> NPUNativeFunctions::npu_flash_attention_score_grad(
    const at::Tensor& key,
    const at::Tensor& value,
    const at::Tensor& dx,
    const at::Tensor& query,
    const at::Tensor& aten_mask,
    const c10::optional<at::Tensor>& drop_mask,
    const c10::optional<at::Tensor>& softmax_max,
    const c10::optional<at::Tensor>& softmax_sum,
    const c10::optional<at::Tensor>& softmax_res_ex,
    const at::Scalar& scale,
    at::IntArrayRef softmax_axes,
    float keep_prob,
    bool query_transpose,
    bool key_transpose,
    bool value_transpose) {
  at::Tensor& softmax_res = c10::value_or_else(softmax_res_ex, [] {return at::Tensor();});
  if (!softmax_res.defined()) {
    // softmax_res 计算流
    c10::SmallVector<int64_t, SIZE> output0_size = {query.size(0), query.size(1), query.size(2), key.size(2)};
    at::Tensor bmm_qk = OpPreparation::ApplyTensor(query, output0_size);
    batch_matmul_impl(query, key, bmm_qk, false, true);
    at::Tensor mul0_res = at::mul(bmm_qk, scale);
    at::Tensor add_res = at::add(mul0_res, aten_mask);
    at::Tensor sub_res = at::sub(add_res, softmax_max);
    at::Tensor exp_res = at::exp(sub_res);
    at::Tensor softmax_res = at::div(exp_res, softmax_sum);
  }
  // dv 计算流
  at::Tensor& mask = c10::value_or_else(drop_mask, [] {return at::Tensor();});
  if (mask.defined()) {
    at::Tensor dropout1_res = OpPreparation::ApplyTensor(softmax_res);
    at::Scalar prob0 = at::Scalar(keep_prob);
    softmax_res = at::dropout_do_mask(dropout1_res, softmax_res, mask, prob0);
  }
  c10::SmallVector<int64_t, SIZE> output4_size = {dx.size(0), dx.size(1), softmax_res.size(3), dx.size(3)};
  at::Tensor bmm4_res = OpPreparation::ApplyTensor(dx, output4_size);
  batch_matmul_impl(softmax_res, dx, bmm4_res, true, false);
  c10::SmallVector<int64_t, SHAPE_SIZE> perm = {0, 2, 1, 3};
  at::Tensor dv = NPUNativeFunctions::npu_transpose(bmm4_res, perm, true);
  // dq, dk 计算流
  c10::SmallVector<int64_t, SIZE> output1_size = {dx.size(0), dx.size(1), dx.size(2), value.size(2)};
  at::Tensor bmm1_res = OpPreparation::ApplyTensor(dx, output1_size);
  batch_matmul_impl(dx, value, bmm1_res, false, true);
  if (mask.defined()) {
    at::Tensor dropout0_res = OpPreparation::ApplyTensor(bmm1_res);
    at::Scalar prob1 = at::Scalar(keep_prob);
    bmm1_res = at::dropout_do_mask(dropout0_res, bmm1_res, mask, prob1);
  }
  at::Tensor softmax_grad_res = OpPreparation::ApplyTensor(softmax_res, bmm1_res.sizes());
  softmax_grad_impl(softmax_res, bmm1_res, softmax_grad_res, axes);
  at::Tensor mul2_res = at::mul(softmax_grad_res, scale);
  c10::SmallVector<int64_t, SIZE> output2_size = {mul2_res.size(0), mul2_res.size(1), mul2_res.size(2), key.size(3)};
  at::Tensor bmm2_res = OpPreparation::ApplyTensor(mul2_res, output2_size);
  batch_matmul_impl(mul2_res, key, bmm2_res, false, false);
  at::Tensor dq = NPUNativeFunctions::npu_transpose(bmm2_res, perm, true);
  c10::SmallVector<int64_t, SIZE> output3_size = {mul2_res.size(0), mul2_res.size(1), mul2_res.size(3), query.size(3)};
  at::Tensor bmm3_res = OpPreparation::ApplyTensor(mul2_res, output3_size);
  batch_matmul_impl(mul2_res, query, bmm3_res, true, false);
  at::Tensor dk = NPUNativeFunctions::npu_transpose(bmm3_res, perm, true);
  return std::tie(dq, dk, dv);
}

class NPUFlashAttentionScoreFunction : public torch::autograd::Function<NPUFlashAttentionScoreFunction> {
public:
  static tensor_list forward(AutogradContext *ctx,
    const at::Tensor& query_layer,
    const at::Tensor& key_layer,
    c10::optional<at::Tensor>& value_layer_opt,
    c10::optional<at::Tensor>& ln_x_opt,
    c10::optional<at::Tensor>& kernel_value_opt,
    c10::optional<at::Tensor>& bias_opt,
    c10::optional<at::Tensor>& mask_opt,
    c10::optional<at::Tensor>& padding_mask_1_opt,
    c10::optional<at::Tensor>& padding_mask_2_opt,
    const at::Scalar& scale,
    double keep_prob,
    bool query_transpose,
    bool key_transpose,
    bool value_transpose,
    bool mm_score_transpose_a,
    bool mm_score_transpose_b,
    at::IntArrayRef axes) {
    const at::Tensor& value_layer = c10::value_or_else(value_layer_opt, [] {return at::Tensor();});
    const at::Tensor& ln_x = c10::value_or_else(ln_x_opt, [] {return at::Tensor();});
    const at::Tensor& kernel_value = c10::value_or_else(kernel_value_opt, [] {return at::Tensor();});
    const at::Tensor& bias = c10::value_or_else(bias_opt, [] {return at::Tensor();});
    const at::Tensor& padding_mask_1 = c10::value_or_else(padding_mask_1_opt, [] {return at::Tensor();});
    const at::Tensor& padding_mask_2 = c10::value_or_else(padding_mask_2_opt, [] {return at::Tensor();});
    const at::Tensor& drop_mask = c10::value_or_else(mask_opt, [] {return at::Tensor();});
    bool optional_out_flag[5] = {0};

    auto outputSizes = flash_attention_score_infer_shape(query_layer, value_layer); // 需要根据shape计算那些输出，应该是三个
    optional_out_flag[0] = true;
    at::Tensor attention_score = OpPreparation::ApplyTensor(query_layer, std::get<0>(outputSizes));
    at::Tensor value_out;
    at::Tensor softmax_max;
    at::Tensor softmax_sum;
    at::Tensor softmax_output;

    if (!outputSizes[1].isempty()) {
      value_out = OpPreparation::ApplyTensor(query_layer, std::get<1>(outputSizes));
      optional_out_flag[1] = true;
    }
    if (!outputSizes[2].isempty()) {
      softmax_output = OpPreparation::ApplyTensor(query_layer, std::get<2>(outputSizes));
      optional_out_flag[2] = true;
    } else {
      softmax_max = OpPreparation::ApplyTensor(query_layer, std::get<3>(outputSizes));
      optional_out_flag[3] = true;
      softmax_sum = OpPreparation::ApplyTensor(query_layer, std::get<4>(outputSizes));
      optional_out_flag[4] = true;
    }

    tensor_list result_list = npu_flash_attention_score_impl(
      attention_score, value_out, softmax_output, softmax_max, softmax_sum,
      query_layer, key_layer, value_layer, ln_x, kernel_value, bias, mask, padding_mask_1, padding_mask_2, scale,
      keep_prob, query_transpose, key_transpose, value_transpose, mm_score_transpose_a, mm_score_transpose_b, axes,
      optional_out_flag);
    ctx->save_for_backward({softmax_output, query_layer, key_layer, value_layer, drop_mask, padding_mask_1});
    ctx->saved_data["scale"] = scale;
    ctx->saved_data["keep_prob"] = keep_prob;
    ctx->saved_data["query_transpose"] = query_transpose;
    ctx->saved_data["key_transpose"] = key_transpose;
    ctx->saved_data["value_transpose"] = value_transpose;
    ctx->saved_data["softmax_axes"] = axes;
    return result_list;
  }

  static tensor_list backward(AutogradContext *ctx,
      tensor_list grad_outputs) {
    auto scale = ctx->saved_data["scale"].toScalar();
    auto keep_prob = ctx->saved_data["keep_prob"].toDouble();
    auto query_transpose = ctx->saved_data["query_transpose"].toBool();
    auto key_transpose = ctx->saved_data["key_transpose"].toBool();
    auto value_transpose = ctx->saved_data["value_transpose"].toBool();
    auto saved = ctx->get_saved_variables();
    auto softmax_res_ex = saved[0];
    auto query = saved[1];
    auto key = saved[2];
    auto value = saved[3];
    auto drop_mask = saved[4];
    auto aten_mask = saved[5];
    auto softmax_max = saved[6];
    auto softmax_sum = saved[7];
    tuple<at::Tensor, at::Tensor, at::Tensor> result = NPUNativeFunctions::npu_flash_attention_score_grad(
        key, value, grad_outputs[0], query, aten_mask, drop_mask, softmax_max,
        softmax_sum, softmax_res_ex, scale, keep_prob, query_transpose, key_transpose, value_transpose);
    tensor_list output = {
        std::get<0>(result),
        std::get<1>(result),
        std::get<2>(result),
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

tensor_list NPUNativeFunctions::npu_flash_attention_score(
    const at::Tensor& query_layer,
    const at::Tensor& key_layer,
    c10::optional<at::Tensor>& value_layer,
    c10::optional<at::Tensor>& ln_x,
    c10::optional<at::Tensor>& kernel_value,
    c10::optional<at::Tensor>& bias,
    c10::optional<at::Tensor>& mask,
    c10::optional<at::Tensor>& padding_mask_1,
    c10::optional<at::Tensor>& padding_mask_2,
    const at::Scalar& scale,
    double keep_prob,
    bool query_transpose,
    bool key_transpose,
    bool value_transpose,
    bool mm_score_transpose_a,
    bool mm_score_transpose_b,
    at::IntArrayRef axes) {
  return NPUFlashAttentionScoreFunction::apply(
      query_layer, key_layer, value_layer, ln_x, kernel_value, bias, mask, padding_mask_1, padding_mask_2, scale,
      keep_prob, query_transpose, key_transpose, value_transpose, mm_score_transpose_a, mm_score_transpose_b, axes);
}

} // namespace native
} // namespace at_npu
