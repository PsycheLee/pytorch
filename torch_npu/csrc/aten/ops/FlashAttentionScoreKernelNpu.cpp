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
#include "torch_npu/csrc/framework/OpCmdHelper.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "torch_npu/csrc/core/npu/NpuVariables.h"

namespace at_npu {
namespace native {
using torch::autograd::AutogradContext;
using torch::autograd::Function;
using tensor_list = std::vector<at::Tensor>;

#define CONVERT_ACL_TENSOR(at_tensor, convert_func)                       \
  aclTensorDesc* at_tensor##_desc = nullptr;                              \
  aclDataBuffer* at_tensor##_buffer = nullptr;                            \
  do {                                                                    \
    if ((at_tensor).defined()) {                                          \
      at::Tensor contiguous_tensor =                                      \
          (at_tensor).is_contiguous() ? (at_tensor) : (at_tensor).contiguous(); \
      std::tuple<aclTensorDesc *, aclDataBuffer *> acl_tuple =            \
          OpCmdHelper::convert_func(contiguous_tensor, "");               \
      at_tensor##_desc = std::get<0>(acl_tuple);                          \
      at_tensor##_buffer = std::get<1>(acl_tuple);                        \
      acl_tensor_descs.emplace_back(at_tensor##_desc);                    \
      acl_data_buffers.emplace_back(at_tensor##_buffer);                  \
    }                                                                     \
  } while(false)                                                          \

extern "C" int32_t AclopBuiltinFlashAttentionScoreRunForWorkspace(
    aclTensorDesc *query_desc, aclDataBuffer *query_buffer, 
    aclTensorDesc *key_desc, aclDataBuffer *key_buffer, 
    aclTensorDesc *value_desc, aclDataBuffer *value_buffer, 
    aclTensorDesc *pse_desc, aclDataBuffer *pse_buffer,
    aclTensorDesc *drop_mask_desc, aclDataBuffer *drop_mask_buffer,
    aclTensorDesc *padding_mask_desc, aclDataBuffer *padding_mask_buffer,
    aclTensorDesc *atten_mask_desc, aclDataBuffer *atten_mask_buffer,
    void *query_transpose, size_t query_transpose_size,
    void *key_transpose, size_t key_transpose_size,
    void *value_transpose, size_t value_transpose_size,
    void *scale_value, size_t scale_value_size, 
    void *keep_prob, size_t keep_prob_size,
    void *is_transpose_out, size_t is_transpose_out_size,
    void *is_flash, size_t is_flash_size,
    aclTensorDesc *softmax_max_desc, aclDataBuffer *softmax_max_buffer, 
    aclTensorDesc *softmax_sum_desc, aclDataBuffer *softmax_sum_buffer,
    aclTensorDesc *softmax_out_desc, aclDataBuffer *softmax_out_buffer, 
    aclTensorDesc *attention_out_desc,
    aclDataBuffer *attention_out_buffer, 
    size_t *workspace_len, 
    void **handle);

extern "C" int32_t AclopBuiltinFlashAttentionScoreRunWithWorkspace(
    void *handle, aclrtStream stream, void *workspace, size_t workspace_len);

inline bool is_compute_with_flash(const at::Tensor &query_layer) {
  return true;
}

bool is_fused(const at::Tensor &query_layer) {
  return false;
}

tuple<c10::SmallVector<int64_t, SIZE>, c10::SmallVector<int64_t, SIZE>, c10::SmallVector<int64_t, SIZE>, c10::SmallVector<int64_t, SIZE>> flash_attention_score_infer_shape(
    const at::Tensor &query_layer, const at::Tensor &value_layer, bool &is_flash)
{
  c10::SmallVector<int64_t, SIZE> attention_score_output_shape = {
      query_layer.size(0), query_layer.size(2), query_layer.size(1) * query_layer.size(3) 
  };
  c10::SmallVector<int64_t, SIZE> softmax_output_shape = {
      query_layer.size(0), query_layer.size(1), query_layer.size(2), query_layer.size(2) 
  };

  static std::map<at::ScalarType, int64_t> broadcast_sizes = {
      {at::ScalarType::Half, 16}, {at::ScalarType::Float, 8} 
  };
  at::ScalarType scalar_type = query_layer.scalar_type();
  TORCH_CHECK(scalar_type == at::ScalarType::Half || scalar_type == at::ScalarType::Float, "Unsupported dtype!");

  c10::SmallVector<int64_t, SIZE> softmax_max_shape = {
      query_layer.size(0), query_layer.size(1), query_layer.size(2), broadcast_sizes[scalar_type] };
  c10::SmallVector<int64_t, SIZE> softmax_sum_shape = {
      query_layer.size(0), query_layer.size(1), query_layer.size(2), query_layer.size(3) };
  is_flash = is_compute_with_flash(query_layer);
  if (!is_flash) {
    return tuple<c10::SmallVector<int64_t, SIZE>, c10::SmallVector<int64_t, SIZE>, c10::SmallVector<int64_t, SIZE>,
        c10::SmallVector<int64_t, SIZE>>(attention_score_output_shape, softmax_output_shape, {}, {});
  }

  return tuple<c10::SmallVector<int64_t, SIZE>, c10::SmallVector<int64_t, SIZE>, c10::SmallVector<int64_t, SIZE>,
      c10::SmallVector<int64_t, SIZE>>(attention_score_output_shape, {}, softmax_max_shape, softmax_sum_shape);
}

vector<at::Tensor> npu_self_attention_score_kernel(const at::Tensor &query_layer, const at::Tensor &key_layer,
    const at::Tensor &value_layer, const at::Tensor &pse, const at::Tensor &drop_mask, const at::Tensor &padding_mask,
    const at::Tensor &atten_mask, bool query_transpose, bool key_transpose, bool value_transpose,
    double scale, double keep_prob,
    bool is_transpose_out)
{
  at::Tensor query = query_layer;
  if (query_transpose) {
    query = query.transpose(-1, -2);
  }
  at::Tensor key = key_layer;
  if (key_transpose) {
    key = key.transpose(-1, -2);
  }

  at::Tensor value = value_layer;
  if (value_transpose) {
    value = value.transpose(-1, -2);
  }

  at::Tensor atten_score = NPUNativeFunctions::npu_bmmV2(query, key, c10::SmallVector<int64_t, SIZE>());

  float alpha = 1.0;
  if (pse.defined()) {
    NPUNativeFunctions::add_(atten_score, pse, at::Scalar(alpha));
  }

  NPUNativeFunctions::mul_(atten_score, at::Scalar(scale));

  if (atten_mask.defined()) {
    NPUNativeFunctions::add_(atten_score, atten_mask, at::Scalar(alpha));
  }

  if (padding_mask.defined()) {
    NPUNativeFunctions::add_(atten_score, padding_mask, at::Scalar(alpha));
  }

  int64_t dim = -1;
  at::Tensor sorfmax_out = at::softmax(atten_score, dim);

  at::Tensor attn_probs = sorfmax_out;
  if (drop_mask.defined()) {
    auto attn_probs_tuple = NPUNativeFunctions::npu_dropout_do_mask(sorfmax_out, drop_mask, keep_prob);
    attn_probs = std::get<0>(attn_probs_tuple);
  }

  at::Tensor attention_score = NPUNativeFunctions::npu_bmmV2(attn_probs, value, c10::SmallVector<int64_t, SIZE>());
      
  if (is_transpose_out) {
    return { attention_score.transpose(-2, -3), at::Tensor(), at::Tensor(), sorfmax_out };
  }
  return { attention_score, at::Tensor(), at::Tensor(), sorfmax_out };
}

void acl_destroy_tensor(vector<aclTensorDesc *> acl_tensor_descs, vector<aclDataBuffer *> acl_data_buffers) {
  for (auto &acl_tensor_desc : acl_tensor_descs) {
    aclDestroyTensorDesc(acl_tensor_desc);
  }
  for (auto &acl_data_buffer : acl_data_buffers) {
    aclDestroyDataBuffer(acl_data_buffer);
  }
}

vector<at::Tensor> npu_flash_attention_score_kernel(at::Tensor &attention_score, at::Tensor &softmax_out,
    at::Tensor &softmax_max, at::Tensor &softmax_sum, const at::Tensor &query_layer, const at::Tensor &key_layer,
    const at::Tensor &value_layer, const at::Tensor &pse, const at::Tensor &drop_mask, const at::Tensor &padding_mask,
    const at::Tensor &atten_mask, bool query_transpose, bool key_transpose, bool value_transpose, 
    double scale, double keep_prob,
    bool is_transpose_out, bool is_flash)
{
  vector<aclTensorDesc *> acl_tensor_descs;
  vector<aclDataBuffer *> acl_data_buffers;
  CONVERT_ACL_TENSOR(query_layer, CovertTensorToAclInput);
  CONVERT_ACL_TENSOR(key_layer, CovertTensorToAclInput);
  CONVERT_ACL_TENSOR(value_layer, CovertTensorToAclInput);
  CONVERT_ACL_TENSOR(pse, CovertTensorToAclInput);
  CONVERT_ACL_TENSOR(drop_mask, CovertTensorToAclInput);
  CONVERT_ACL_TENSOR(padding_mask, CovertTensorToAclInput);
  CONVERT_ACL_TENSOR(atten_mask, CovertTensorToAclInput);

  CONVERT_ACL_TENSOR(attention_score, CovertToAclOutput);
  CONVERT_ACL_TENSOR(softmax_out, CovertToAclOutput);
  CONVERT_ACL_TENSOR(softmax_max, CovertToAclOutput);
  CONVERT_ACL_TENSOR(softmax_sum, CovertToAclOutput);

  float keep_prob_acl = static_cast<float>(keep_prob);
  float scale_acl = static_cast<float>(scale);
  void *handle = nullptr;
  size_t workspace_len = 0;
  auto ret = AclopBuiltinFlashAttentionScoreRunForWorkspace(
      query_layer_desc, query_layer_buffer, 
      key_layer_desc, key_layer_buffer, 
      value_layer_desc, value_layer_buffer, 
      pse_desc, pse_buffer, 
      drop_mask_desc, drop_mask_buffer, 
      padding_mask_desc, padding_mask_buffer,
      atten_mask_desc, atten_mask_buffer,
      &query_transpose, sizeof(bool),
      &key_transpose, sizeof(bool),
      &value_transpose,  sizeof(bool),
      &scale_acl, sizeof(float),
      &keep_prob_acl, sizeof(float),
      &is_transpose_out, sizeof(bool),
      &is_flash, sizeof(bool), 
      softmax_max_desc, softmax_max_buffer,
      softmax_sum_desc, softmax_sum_buffer,
      softmax_out_desc, softmax_out_buffer,
      attention_score_desc, attention_score_buffer,
      &workspace_len,
      &handle);

  if (ret != 0 || workspace_len == 0) {
	  TORCH_CHECK(ret == 0, "Failed to compute workspace." );
	  TORCH_CHECK(workspace_len != 0, "The workspace should be greater than 0." );
    return { attention_score, softmax_max, softmax_sum, softmax_out};
  }
  
  auto workspace_tensor = at::empty({static_cast<int64_t>(workspace_len)}, query_layer.options().dtype(at::kByte));
  void *workspace_addr = workspace_tensor.storage().data();

  aclrtStream acl_stream = c10_npu::getCurrentNPUStreamNoWait();
  auto acl_func = [=]() -> int {
    auto ret1 = AclopBuiltinFlashAttentionScoreRunWithWorkspace(handle, acl_stream, workspace_addr, workspace_len);
    TORCH_CHECK(ret1 == 0, "The FlashAttentionScore operator fails to run with workspace." );
    TORCH_CHECK(aclrtSynchronizeStreamWithTimeout(acl_stream, 5000) != ACL_SUCCESS, "Synchronize stream failed." );
    acl_destroy_tensor(acl_tensor_descs, acl_data_buffers);
    return 0;
  };

  OpCommand cmd;
  cmd.Name("FlashAttentionScore")
     .SetCustomHandler(acl_func)
     .Run();
  return { attention_score, softmax_max, softmax_sum, softmax_out};
}

vector<at::Tensor> npu_flash_attention_score_impl_fwd(
    const at::Tensor &query_layer, const at::Tensor &key_layer, const at::Tensor &value_layer, 
    const at::Tensor &pse, const at::Tensor &drop_mask, const at::Tensor &padding_mask,
    const at::Tensor &atten_mask, bool query_transpose, bool key_transpose, bool value_transpose, 
    double scale, double keep_prob, bool is_transpose_out, bool &is_flash)
{
  auto output_sizes = flash_attention_score_infer_shape(query_layer, value_layer, is_flash);

  if (is_fused(query_layer)) {
    at::Tensor attention_score = OpPreparation::ApplyTensor(query_layer, std::get<0>(output_sizes));
    at::Tensor softmax_max;
    at::Tensor softmax_sum;
    at::Tensor softmax_out;
    if (is_flash) {
      softmax_max = OpPreparation::ApplyTensor(query_layer, std::get<2>(output_sizes));
      softmax_sum = OpPreparation::ApplyTensor(query_layer, std::get<3>(output_sizes));
    } else {
      softmax_out = OpPreparation::ApplyTensor(query_layer, std::get<1>(output_sizes));
    }
    
    return npu_flash_attention_score_kernel(attention_score, softmax_out, softmax_max, softmax_sum, query_layer,
        key_layer, value_layer, pse, drop_mask, padding_mask, atten_mask, query_transpose, key_transpose, value_transpose,
        scale, keep_prob, is_transpose_out, is_flash);
  } else {
    is_flash = false;
    return npu_self_attention_score_kernel(query_layer, key_layer, value_layer, pse, drop_mask, padding_mask, atten_mask,
        query_transpose, key_transpose, value_transpose, scale, keep_prob, is_transpose_out);
  }
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> NPUNativeFunctions::npu_flash_attention_score_grad(const at::Tensor &key_layer,
    const at::Tensor &value_layer, const at::Tensor &dx, const at::Tensor &query_layer, const at::Tensor &aten_mask,
    const at::Tensor &padding_mask, const at::Tensor &drop_mask, const at::Tensor &softmax_max,
    const at::Tensor &softmax_sum, const at::Tensor &softmax_res, double scale_value, double keep_prob, bool query_transpose,
    bool key_transpose, bool value_transpose, bool is_transpose_out)
{
  at::Tensor query(query_layer);
  at::Tensor key(key_layer);
  at::Tensor value(value_layer);
  if (query_transpose) {
    query = query.transpose(-1, -2);
  }
  if (key_transpose) {
    key = key.transpose(-1, -2);
  }
  if (value_transpose) {
    value = value.transpose(-1, -2);
  }
  at::Scalar scale = at::Scalar(scale_value);
  if (!softmax_res.defined()) {
    // softmax_res 计算流
    at::Tensor key_T = key.transpose(-1, -2);
    at::Tensor bmm_qk = NPUNativeFunctions::npu_bmmV2(query, key_T, c10::SmallVector<int64_t, SIZE>());
    at::Tensor mul0_res = at::mul(bmm_qk, scale);
    at::Tensor add_res = at::add(mul0_res, aten_mask);
    at::Tensor sub_res = at::sub(add_res, softmax_max);
    at::Tensor exp_res = at::exp(sub_res);
    at::Tensor softmax_res = at::div(exp_res, softmax_sum);
  }
  at::Tensor dq, dk, dv;
  // dv 计算流
  if (drop_mask.defined()) {
    at::Tensor dropout1_res = std::get<0>(NPUNativeFunctions::npu_dropout_do_mask(softmax_res, drop_mask, keep_prob));
    at::Tensor dropout1_res_T = dropout1_res.transpose(-1, -2);
    dv = NPUNativeFunctions::npu_bmmV2(dropout1_res_T, dx, c10::SmallVector<int64_t, SIZE>());
  } else {
    at::Tensor softmax_res_T = softmax_res.transpose(-1, -2);
    dv = NPUNativeFunctions::npu_bmmV2(softmax_res_T, dx, c10::SmallVector<int64_t, SIZE>());
  }
  // dq, dk 计算流
  at::Tensor value_T = value.transpose(-1, -2);
  at::Tensor bmm1_res = NPUNativeFunctions::npu_bmmV2(dx, value_T, c10::SmallVector<int64_t, SIZE>());
  if (drop_mask.defined()) {
    at::Tensor dropout0_res = std::get<0>(NPUNativeFunctions::npu_dropout_do_mask(bmm1_res, drop_mask, keep_prob));
    at::Tensor softmax_grad_res = NPUNativeFunctions::_softmax_backward_data(dropout0_res, softmax_res, -1, softmax_res);
    at::Tensor mul2_res = at::mul(softmax_grad_res, scale);
    dq = NPUNativeFunctions::npu_bmmV2(mul2_res, key, c10::SmallVector<int64_t, SIZE>());
    at::Tensor mul2_res_T = mul2_res.transpose(-1, -2);
    dk = NPUNativeFunctions::npu_bmmV2(mul2_res_T, query, c10::SmallVector<int64_t, SIZE>());
  } else {
    at::Tensor softmax_grad_res = NPUNativeFunctions::_softmax_backward_data(bmm1_res, softmax_res, -1, softmax_res);
    at::Tensor mul2_res = at::mul(softmax_grad_res, scale);
    dq = NPUNativeFunctions::npu_bmmV2(mul2_res, key, c10::SmallVector<int64_t, SIZE>());
    at::Tensor mul2_res_T = mul2_res.transpose(-1, -2);
    dk = NPUNativeFunctions::npu_bmmV2(mul2_res_T, query, c10::SmallVector<int64_t, SIZE>());
  }
  if (is_transpose_out) {
    dq = dq.transpose(1, 2);
    dk = dk.transpose(1, 2);
    dv = dv.transpose(1, 2);
  }
  return std::tie(dq, dk, dv);
}

void check_inputs(const at::Tensor &query_layer, const at::Tensor &key_layer, const at::Tensor &value_layer,
    const at::Tensor &pse, const at::Tensor &drop_mask, const at::Tensor &padding_mask, const at::Tensor &atten_mask)
{
  TORCH_CHECK(query_layer.dim() == 4 && (query_layer.scalar_type() == at::kHalf || query_layer.scalar_type() == at::kFloat),
      "Unsupported input query dims: ", query_layer.dim(), "or dtype: ", query_layer.scalar_type(),
      ". The dim has to be 4-D and dtype has to be float or half!");
  TORCH_CHECK(key_layer.dim() == 4 && (key_layer.scalar_type() == at::kHalf || key_layer.scalar_type() == at::kFloat),
      "Unsupported input key dims: ", key_layer.dim(), "or dtype: ", key_layer.scalar_type(),
      ". The dim has to be 4-D and dtype has to be float or half!");
  TORCH_CHECK(value_layer.dim() == 4 && (value_layer.scalar_type() == at::kHalf || value_layer.scalar_type() == at::kFloat),
      "Unsupported input value dims: ", value_layer.dim(), "or dtype: ", value_layer.scalar_type(),
      ". The dim has to be 4-D and dtype has to be float or half!");
}

class NPUFlashAttentionScoreFunction : public torch::autograd::Function<NPUFlashAttentionScoreFunction> {
public:
  static std::vector<at::Tensor> forward(AutogradContext *ctx, const at::Tensor &query_layer, const at::Tensor &key_layer,
      const at::Tensor &value_layer, const c10::optional<at::Tensor> &pse_opt, 
      const c10::optional<at::Tensor> &drop_mask_opt, const c10::optional<at::Tensor> &padding_mask_opt,
      const c10::optional<at::Tensor> &atten_mask_opt, bool query_transpose, bool key_transpose, bool value_transpose,
      double scale, double keep_prob, bool is_transpose_out)
  {
    const at::Tensor &pse = pse_opt.value_or(at::Tensor());
    const at::Tensor &padding_mask = padding_mask_opt.value_or(at::Tensor());
    const at::Tensor &atten_mask = atten_mask_opt.value_or(at::Tensor());
    const at::Tensor &drop_mask = drop_mask_opt.value_or(at::Tensor());

    check_inputs(query_layer, key_layer, value_layer, pse, drop_mask, padding_mask, atten_mask);
    bool is_flash = false;
    std::vector<at::Tensor> result_list = npu_flash_attention_score_impl_fwd(query_layer, key_layer, value_layer, pse, drop_mask,
        padding_mask, atten_mask, query_transpose, key_transpose, value_transpose, scale, keep_prob, is_transpose_out, is_flash);

    at::AutoNonVariableTypeMode g;

    ctx->save_for_backward({result_list[1], result_list[2], result_list[3], pse, drop_mask, padding_mask, atten_mask});
    
    ctx->saved_data["is_flash"] = is_flash;
    ctx->saved_data["scale"] = scale;
    ctx->saved_data["keep_prob"] = keep_prob;
    ctx->saved_data["query_transpose"] = query_transpose;
    ctx->saved_data["key_transpose"] = key_transpose;
    ctx->saved_data["value_transpose"] = value_transpose;
    ctx->saved_data["is_transpose_out"] = is_transpose_out;

    TORCH_CHECK(result_list[0].defined(), "result must defined");
    if (is_flash) {
      return {result_list[0], result_list[1], result_list[2]};
    }
    return {result_list[0], result_list[3]};
  }

  static std::vector<at::Tensor> backward(AutogradContext *ctx, std::vector<at::Tensor> grad_outputs)
  {
    auto scale = ctx->saved_data["scale"].toDouble();
    auto keep_prob = ctx->saved_data["keep_prob"].toDouble();
    auto query_transpose = ctx->saved_data["query_transpose"].toBool();
    auto key_transpose = ctx->saved_data["key_transpose"].toBool();
    auto value_transpose = ctx->saved_data["value_transpose"].toBool();
    auto is_transpose_out = ctx->saved_data["is_transpose_out"].toBool();
    auto is_flash = ctx->saved_data["is_flash"].toBool();
    auto saved = ctx->get_saved_variables();

    auto query = saved[0];
    auto key = saved[1];
    auto value = saved[2];
    auto softmax_max = saved[3];
    auto softmax_sum = saved[4];
    auto softmax_res_ex = saved[5];
    auto pse = saved[6];
    auto drop_mask = saved[7];
    auto padding_mask = saved[8];
    auto atten_mask = saved[9];

    tuple<at::Tensor, at::Tensor, at::Tensor> result = NPUNativeFunctions::npu_flash_attention_score_grad(key,
        value, grad_outputs[0], query, atten_mask, padding_mask, drop_mask, softmax_max, softmax_sum, softmax_res_ex,
        scale, keep_prob, query_transpose, key_transpose, value_transpose, is_transpose_out);
    tensor_list output = { std::get<0>(result), std::get<1>(result), std::get<2>(result) };

    return output;
  }
};

std::vector<at::Tensor> NPUNativeFunctions::npu_flash_attention_score(const at::Tensor &query_layer, const at::Tensor &key_layer,
    const at::Tensor &value_layer, const c10::optional<at::Tensor> &pse,
    const c10::optional<at::Tensor> &drop_mask, const c10::optional<at::Tensor> &padding_mask,
    const c10::optional<at::Tensor> &atten_mask, bool query_transpose, bool key_transpose, bool value_transpose,
    double scale, double keep_prob, bool is_transpose_out)
{
  return NPUFlashAttentionScoreFunction::apply(query_layer, key_layer, value_layer, pse, drop_mask, padding_mask,
      atten_mask, query_transpose, key_transpose, value_transpose, scale, keep_prob, is_transpose_out);
}
} // namespace native
} // namespace at_npu
