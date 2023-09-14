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

#include "torch_npu/csrc/core/npu/SecondaryStreamGuard.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/aten/ops/op_api/op_api_common.h"
#include "torch_npu/csrc/aten/NPUGeneratorImpl.h"


namespace at_npu {
namespace native {

using torch::autograd::AutogradContext;
using torch::autograd::Function;

enum class DropOutStatus{
  DROPOUT_NORMAL = 0,
  DROPOUT_NONE,
  DROPOUT_ALL
};
 
DropOutStatus get_status(double keep_prob) {
  if (keep_prob == 0) {
    return DropOutStatus::DROPOUT_ALL;
  }
  if (keep_prob == 1.) {
    return DropOutStatus::DROPOUT_NONE;
  }
  return DropOutStatus::DROPOUT_NORMAL;
}


at::Tensor gen_mask_impl(const at::Tensor &self, const at::Scalar &keep_prob, const at::Scalar &seed,
                         const int64_t offset, const int64_t numels) {
  int64_t length = (numels + 128 - 1) / 128 * 128 / 8;
  c10::TensorOptions options = self.options();
  at::Tensor mask = OpPreparation::ApplyTensorWithoutFormat(at::IntArrayRef{length + 32}, options.dtype(at::kByte));
  at::SmallVector<int64_t, N> offsetList = {0, offset};
  const int64_t seed1 = 0;
  OpCommand cmd;
  cmd.Name("StatelessDropOutGenMask")
      .Input(at::IntArrayRef{numels})
      .Input(keep_prob, self.scalar_type(), CompileType::MEMORY_HOST_COMPILE_DEPENDENT)
      .Input(seed, at::ScalarType::Int)
      .Input(at::Scalar(seed1), at::ScalarType::Int)
      .Input(offsetList, at::kLong, CompileType::MEMORY_HOST_COMPILE_INDEPENDENT)
      .Output(mask)
      .Run();
  return mask;
}

at::Tensor gen_mask_dispatch(const at::Tensor &self, const at::Scalar &keep_prob, const at::Scalar &seed,
                             const int64_t offset, const int64_t numels, const bool gen_mask_parallel, const bool sync) {
  at::Tensor mask;

  if (gen_mask_parallel) {
    auto original_stream = c10_npu::getCurrentNPUStream();
    {
      // During the life cycle of this raii instance, the calcu stream is set as the
      // secondary stream, and tasks are distributed to the secondary stream. At the
      // same time, according to the one-stream-one-pool principle, memory is also
      // alloced from the pool of the secondary stream.
      c10_npu::SecondaryStreamGuard guard(c10_npu::getCurrentSecondaryStream());
      mask = gen_mask_impl(self, keep_prob, seed, offset, numels);
      if (sync) {
        NPU_CHECK_ERROR(c10_npu::acl::AclrtSynchronizeStreamWithTimeout(original_stream));
      }
    }
  } else {
    mask = gen_mask_impl(self, keep_prob, seed, offset, numels);
  }
  return mask;
}

at::Tensor gen_mask(const at::Tensor &self, double keep_prob, int64_t head_num, std::string input_layout, bool gen_mask_parallel,
                            bool sync, int64_t &seed, int64_t &offset, int64_t &numels) {
  at::Tensor drop_mask;
  if (input_layout == "BSH") {
    numels = self.size(0) * head_num * self.size(1) * self.size(1); // [B,N,S,S]
  } else if (input_layout == "SBH") {
    numels = self.size(1) * head_num * self.size(0) * self.size(0); // [B,N,S,S]
  } else if (input_layout == "BNSD") {
    numels = self.size(0) * self.size(1) * self.size(2) * self.size(3); // [B,N,S,D]
  }
  int64_t length = (numels + 128 - 1) / 128 * 128 / 8;
  length += 32;
  if (get_status(keep_prob) == DropOutStatus::DROPOUT_NORMAL) {
    const auto gen = at_npu::detail::getDefaultNPUGenerator();
    auto pair = at::check_generator<NPUGeneratorImpl>(gen)->philox_engine_inputs(10);
    seed = pair.first;
    offset = pair.second;
    drop_mask = gen_mask_dispatch(self, at::Scalar(keep_prob), at::Scalar(seed), offset, numels, gen_mask_parallel, sync);
  } else if (get_status(keep_prob) == DropOutStatus::DROPOUT_ALL) {
    drop_mask = at::zeros(at::IntArrayRef{length}, self.options().dtype(at::kByte));
  }
  return drop_mask;
}

std::vector<at::Tensor> ascend_flash_attention_backward(
  const at::Tensor &attention_score_grad,
  const at::Tensor &query,
  const at::Tensor &key,
  const at::Tensor &value,
  const at::Tensor &atten_mask,
  const at::Tensor &softmax_log_max_sum,
  const at::Tensor &attention_score,
  const at::Tensor &drop_mask,
  double scale_value,
  int64_t head_num,
  const std::string input_layout,
  double keep_prob,
  int64_t pre_tokens,
  int64_t next_tokens,
  bool gen_mask_parallel,
  bool sync)
{
  at::Tensor format_attention_score_grad = NPUNativeFunctions::npu_format_cast(attention_score_grad, ACL_FORMAT_ND);
  at::Tensor format_query = NPUNativeFunctions::npu_format_cast(query, ACL_FORMAT_ND);
  at::Tensor format_key = NPUNativeFunctions::npu_format_cast(key, ACL_FORMAT_ND);
  at::Tensor format_value = NPUNativeFunctions::npu_format_cast(value, ACL_FORMAT_ND);
  at::Tensor format_drop_mask = NPUNativeFunctions::npu_format_cast(drop_mask, ACL_FORMAT_ND);
  at::Tensor format_atten_mask = NPUNativeFunctions::npu_format_cast(atten_mask, ACL_FORMAT_ND);
  at::Tensor format_softmax_log_max_sum = NPUNativeFunctions::npu_format_cast(softmax_log_max_sum, ACL_FORMAT_ND);
  at::Tensor format_attention_score = NPUNativeFunctions::npu_format_cast(attention_score, ACL_FORMAT_ND);

  at::Tensor query_grad = OpPreparation::ApplyTensorWithFormat(format_query, ACL_FORMAT_ND);
  at::Tensor key_grad = OpPreparation::ApplyTensorWithFormat(format_key, ACL_FORMAT_ND);
  at::Tensor value_grad = OpPreparation::ApplyTensorWithFormat(format_value, ACL_FORMAT_ND);

  // sum max
  at::Tensor softmax_out = at::mul(format_attention_score, format_attention_score_grad);
  at::Tensor softmax_out_fp32 = NPUNativeFunctions::npu_dtype_cast(softmax_out, format_softmax_log_max_sum.scalar_type());
  at::Tensor softmax_out_sum_fp32 = OpPreparation::ApplyTensorWithFormat(format_softmax_log_max_sum, ACL_FORMAT_ND);
  NPUNativeFunctions::sum_out(softmax_out_fp32, c10::SmallVector<int64_t, N>{3}, false, softmax_out_fp32.scalar_type(), softmax_out_sum_fp32);

  query_grad.zero_();
  key_grad.zero_();
  value_grad.zero_();

  char* input_layout_ptr = const_cast<char *>(input_layout.c_str());

  EXEC_NPU_NO_FORMAT_CHECK_CMD(aclnnAscendFlashAttentionGrad,
                               format_query, format_key, format_value, format_atten_mask,
                               format_softmax_log_max_sum, softmax_out_sum_fp32, format_attention_score_grad, format_drop_mask,
                               scale_value, head_num, input_layout_ptr, keep_prob, pre_tokens, next_tokens,
                               query_grad, key_grad, value_grad);

  return {query_grad, key_grad, value_grad,
          at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor(), at::Tensor()};
}


class NPUAscendFlashAttentionFunction : public torch::autograd::Function<NPUAscendFlashAttentionFunction> {
public:
  static std::vector<at::Tensor> forward(AutogradContext *ctx,
    const at::Tensor &query, const at::Tensor &key, const at::Tensor &value, const at::Tensor &atten_mask,
    double scale, int64_t head_num, c10::string_view input_layout, double keep_prob,
    int64_t pre_tokens, int64_t next_tokens, bool gen_mask_parallel, bool sync) {
  int64_t B = query.size(0);
  int64_t N = query.size(1);
  int64_t S = query.size(2);
  int64_t D = query.size(3);

  std::string input_layout_str = std::string(input_layout);
  char* input_layout_ptr = const_cast<char *>(input_layout_str.c_str());

  // gen mask
  int64_t seed;
  int64_t offset;
  int64_t numels;
  at::Tensor drop_mask = gen_mask(query, keep_prob, head_num, input_layout_str, gen_mask_parallel, sync, seed, offset, numels);

  at::Tensor format_drop_mask = NPUNativeFunctions::npu_format_cast(drop_mask, ACL_FORMAT_ND);
  at::Tensor format_query = NPUNativeFunctions::npu_format_cast(query, ACL_FORMAT_ND);
  at::Tensor format_key = NPUNativeFunctions::npu_format_cast(key, ACL_FORMAT_ND);
  at::Tensor format_value = NPUNativeFunctions::npu_format_cast(value, ACL_FORMAT_ND);
  at::Tensor format_atten_mask = NPUNativeFunctions::npu_format_cast(atten_mask, ACL_FORMAT_ND);

  at::Tensor softmax_log_max_sum = OpPreparation::ApplyTensorWithoutFormat({B, N, S}, query.options().dtype(at::kFloat));
  at::Tensor attention_score = OpPreparation::ApplyTensorWithoutFormat(query);

  EXEC_NPU_NO_FORMAT_CHECK_CMD(aclnnAscendFlashAttention,
                               format_query, format_key, format_value, format_atten_mask, format_drop_mask,
                               scale, head_num, input_layout_ptr, keep_prob, pre_tokens, next_tokens,
                               softmax_log_max_sum, attention_score);

  at::AutoNonVariableTypeMode g;

  ctx->save_for_backward({format_query, format_key, format_value, format_atten_mask, softmax_log_max_sum, attention_score});
  ctx->saved_data["scale"] = scale;
  ctx->saved_data["keep_prob"] = keep_prob;
  ctx->saved_data["head_num"] = head_num;
  ctx->saved_data["input_layout_ptr"] = input_layout_ptr;
  ctx->saved_data["pre_tokens"] = pre_tokens;
  ctx->saved_data["next_tokens"] = next_tokens;
  ctx->saved_data["gen_mask_parallel"] = gen_mask_parallel;
  ctx->saved_data["sync"] = sync;
  ctx->saved_data["seed"] = seed;
  ctx->saved_data["offset"] = offset;
  ctx->saved_data["numels"] = numels;

  return {softmax_log_max_sum, attention_score};
  }

  static std::vector<at::Tensor> backward(AutogradContext *ctx, std::vector<at::Tensor> grad_outputs)
  {
    auto scale = ctx->saved_data["scale"].toDouble();
    auto keep_prob = ctx->saved_data["keep_prob"].toDouble();
    auto head_num = ctx->saved_data["head_num"].toInt();
    auto input_layout = ctx->saved_data["input_layout_ptr"].toStringRef();
    auto pre_tokens = ctx->saved_data["pre_tokens"].toInt();
    auto next_tokens = ctx->saved_data["next_tokens"].toInt();
    auto gen_mask_parallel = ctx->saved_data["gen_mask_parallel"].toBool();
    auto sync = ctx->saved_data["sync"].toBool();
    auto seed = ctx->saved_data["seed"].toInt();
    auto offset = ctx->saved_data["offset"].toInt();
    auto numels = ctx->saved_data["numels"].toInt();
    auto saved = ctx->get_saved_variables();

    auto query = saved[0];
    auto key = saved[1];
    auto value = saved[2];
    auto atten_mask = saved[3];
    auto softmax_log_max_sum = saved[4];
    auto attention_score = saved[5];

    int64_t length = (numels + 128 - 1) / 128 * 128 / 8;
    length += 32;
    at::Tensor drop_mask;
    if (get_status(keep_prob) == DropOutStatus::DROPOUT_NORMAL) {
      drop_mask = gen_mask_dispatch(query, at::Scalar(keep_prob), at::Scalar(seed), offset, numels, gen_mask_parallel, sync);
    } else if (get_status(keep_prob) == DropOutStatus::DROPOUT_ALL) {
      drop_mask = at::zeros(at::IntArrayRef{length}, query.options().dtype(at::kByte));
    }

    auto results = ascend_flash_attention_backward(grad_outputs[0], query, key, value, atten_mask,
                                                   softmax_log_max_sum, attention_score, drop_mask,
                                                   scale, head_num, input_layout, keep_prob, pre_tokens, next_tokens, gen_mask_parallel, sync);
    return results;
  }
};

std::vector<at::Tensor> NPUNativeFunctions::ascend_flash_attention_grad(
  const at::Tensor &attention_score_grad,
  const at::Tensor &query,
  const at::Tensor &key,
  const at::Tensor &value,
  const at::Tensor &atten_mask,
  const at::Tensor &softmax_log_max_sum,
  const at::Tensor &attention_score,
  double scale_value,
  int64_t head_num,
  c10::string_view input_layout,
  double keep_prob,
  int64_t pre_tokens,
  int64_t next_tokens,
  bool gen_mask_parallel,
  bool sync)
{
  std::string input_layout_str = std::string(input_layout);
  int64_t seed;
  int64_t offset;
  int64_t numels;
  at::Tensor drop_mask = gen_mask(query, keep_prob, head_num, input_layout_str, gen_mask_parallel, sync, seed, offset, numels);

  auto result = ascend_flash_attention_backward(attention_score_grad, query, key, value, atten_mask,
                                                softmax_log_max_sum, attention_score, drop_mask,
                                                scale_value, head_num, input_layout_str, keep_prob, pre_tokens, next_tokens,
                                                gen_mask_parallel, sync);
  return result;
}

std::vector<at::Tensor> NPUNativeFunctions::ascend_flash_attention(
  const at::Tensor &query, const at::Tensor &key, const at::Tensor &value, const at::Tensor &atten_mask,
  double scale, int64_t head_num, c10::string_view input_layout, double keep_prob, int64_t pre_tokens, int64_t next_tokens, bool gen_mask_parallel, bool sync)
{
  return NPUAscendFlashAttentionFunction::apply(query, key, value, atten_mask, scale, head_num, input_layout, keep_prob, pre_tokens, next_tokens, gen_mask_parallel, sync);
}
} // namespace native
} // namespace at_npu
