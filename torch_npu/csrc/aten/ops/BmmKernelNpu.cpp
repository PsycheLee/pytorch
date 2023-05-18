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

#include "torch_npu/csrc/core/npu/register/OptionsManager.h"
#include "torch_npu/csrc/core/npu/NpuVariables.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu {
namespace native {

bool bmm_check_convert_to_mul(const at::Tensor& self, const at::Tensor& mat2) {
  auto cube_num_iter = SOC_VERSION_CUBE_NUM_MAP.find(c10_npu::GetSocVersion());
  auto cube_freq_iter = SOC_VERSION_CUBE_FREQ_MAP.find(c10_npu::GetSocVersion());
  auto vector_num_iter = SOC_VERSION_VECTOR_NUM_MAP.find(c10_npu::GetSocVersion());
  auto data_type_iter = DATA_TYPE_BYTES_MAP.find(self.scalar_type());
  if (!CalcuOpUtil::IsEnableHf32(self) || cube_num_iter == SOC_VERSION_CUBE_NUM_MAP.end() ||
      cube_freq_iter == SOC_VERSION_CUBE_FREQ_MAP.end() || vector_num_iter == SOC_VERSION_VECTOR_NUM_MAP.end() ||
      data_type_iter == DATA_TYPE_BYTES_MAP.end()) {
    return false;
  }
  if ((self.dim() != 3 || mat2.dim() != 3) || (self.size(2) != 1 || mat2.size(1) != 1)) {
    return false;
  }
  int64_t batch_dim = self.size(0);
  int64_t m_dim = self.size(1);
  int64_t n_dim = mat2.size(2);
  int64_t cube_num = cube_num_iter->second;
  int64_t vector_num = vector_num_iter->second;
  int64_t data_type = data_type_iter->second;
  int64_t vector_parallel_n = 256 / data_type;
  double freq = cube_freq_iter->second;
  const int64_t pkg_512 = 512;
  const int64_t pkg_256 = 256;
  const int64_t pkg_128 = 128;
  const int64_t mad_m = 16;
  const int64_t mad_n = 16;
  const int64_t cube_overhead = 21;
  const int64_t vector_overhead = 3;
  const int64_t vector_batch_m = 32;
  const int64_t out_bandwidth = 1600;
  const double expert_ratio = 1.1;

  int64_t line_size = n_dim * data_type;
  int64_t package_divide_num =
      line_size / pkg_512 + (line_size % pkg_512) / pkg_256 + CalcuOpUtil::CeilDiv(line_size % pkg_256, pkg_128);
  double nd_bandwidth_ratio = (double)CalcuOpUtil::CeilDiv(line_size, pkg_512) / package_divide_num;
  double nz2nd_bandwidth_ratio = (double)line_size / CalcuOpUtil::Ceil(line_size, pkg_128);

  double base_out_cycle = batch_dim * m_dim * n_dim * data_type / out_bandwidth / freq;
  double cube_out_cycle = base_out_cycle / nd_bandwidth_ratio / nz2nd_bandwidth_ratio;
  double cube_mad_cycle = batch_dim *
                          (CalcuOpUtil::CeilDiv(m_dim, mad_m) * CalcuOpUtil::CeilDiv(n_dim, mad_n) + cube_overhead) /
                          cube_num;

  double vector_out_cycle = base_out_cycle / nd_bandwidth_ratio;
  double vector_mul_cycle = CalcuOpUtil::Ceil(batch_dim * m_dim, vector_batch_m) *
                            (CalcuOpUtil::CeilDiv(n_dim, vector_parallel_n) + vector_overhead) / vector_num;
  return (cube_mad_cycle + cube_out_cycle > std::max(vector_mul_cycle, vector_out_cycle) * expert_ratio);
}

void bmm_insert_input_transpose(at::Tensor &self, bool &is_self_trans_flex) {
  if (!CalcuOpUtil::IsEnableHf32(self) || self.dim() != 3) {
    return;
  }
  if (CalcuOpUtil::IsTransposeInnerAxis(self)) {
    self = is_self_trans_flex ? self.clone() : self.transpose(-1, -2).clone();
    is_self_trans_flex = !is_self_trans_flex;
  }
}

at::Tensor& NPUNativeFunctions::bmm_out(const at::Tensor& self, const at::Tensor& mat2, at::Tensor& result) {
  at::Tensor contiguous_result = result.is_contiguous() ? result : result.contiguous();

  at::Tensor contiguous_self = self;
  at::Tensor contiguous_mat2 = mat2;
  bool is_self_trans = CalcuOpUtil::IsTransposeLastTwoDims(self);
  bool is_mat2_trans = CalcuOpUtil::IsTransposeLastTwoDims(mat2);

  bmm_insert_input_transpose(contiguous_self, is_self_trans);
  bmm_insert_input_transpose(contiguous_mat2, is_mat2_trans);

  if (!is_self_trans) {
    contiguous_self = NpuUtils::format_contiguous_add_copy_optimize(self);
  }
  if (!is_mat2_trans) {
    contiguous_mat2 = NpuUtils::format_contiguous_add_copy_optimize(mat2);
  }

  // executing the NPU operator
  OpCommand cmd;
  cmd.Name("BatchMatMul")
      .InputWithoutContiguous(contiguous_self)
      .InputWithoutContiguous(contiguous_mat2)
      .Output(contiguous_result)
      .Attr("adj_x1", is_self_trans)
      .Attr("adj_x2", is_mat2_trans)
      .Run();

  if (!result.is_contiguous()) {
    result.copy_(contiguous_result);
  }
  return result;
}

at::Tensor NPUNativeFunctions::bmm(const at::Tensor& self, const at::Tensor& mat2) {
  if (bmm_check_convert_to_mul(self, mat2)) {
    return NPUNativeFunctions::mul(self, mat2);
  }
  // calculate the output size
  auto output_size = {self.size(0), self.size(1), mat2.size(2)};

  // construct the output tensor of the NPU
  at::Tensor result;
  bool need_nd_out = false;
  // 检查是否指定mm输出为NCHW。待NLP模型总体策略制定后删去
  if ((self.scalar_type() == at::ScalarType::Half)) {
    // check is 16-algined with high-performance
    auto isAligin = [&]() {
      return (!(static_cast<uint64_t>(self.size(1)) & 0x0000000F)) &&
             (!(static_cast<uint64_t>(self.size(2)) & 0x0000000F)) &&
             (!(static_cast<uint64_t>(mat2.size(1)) & 0x0000000F)) &&
             (!(static_cast<uint64_t>(mat2.size(2)) & 0x0000000F));
    };
    static auto mm_bmm_nd = !env::CheckMmBmmNDDisable();
    static bool is_support_nd_out = c10_npu::GetSocVersion() >= c10_npu::SocVersion::Ascend910B1;
    // There is a data trampling problem in non-aligned scenes. For the time being, only aligned scenes are supported.
    if (FormatHelper::IsBaseFormatType(self) && FormatHelper::IsBaseFormatType(mat2) &&
        mm_bmm_nd && ((is_support_nd_out && CalcuOpUtil::IsNdToNzOnTheFly(self, mat2)) ||
        (!is_support_nd_out && isAligin()))) {
      result = OpPreparation::ApplyTensorWithFormat(output_size, self.options(), ACL_FORMAT_ND);
    } else {
      result = OpPreparation::ApplyTensorWithFormat(output_size, self.options(), ACL_FORMAT_FRACTAL_NZ, true);
      need_nd_out = mm_bmm_nd;
    }
  } else {
    result = OpPreparation::ApplyTensorWithFormat(output_size, self.options(), ACL_FORMAT_ND);
  }

  // calculate the output result of the NPU
  NPUNativeFunctions::bmm_out(self, mat2, result);
  if (need_nd_out) {
    result = NPUNativeFunctions::npu_format_cast(result, ACL_FORMAT_ND);
  }
  return result;
}

at::Tensor NPUNativeFunctions::_bmm(const at::Tensor& self, const at::Tensor& mat2, bool deterministic) {
  return NPUNativeFunctions::bmm(self, mat2);
}

at::Tensor& NPUNativeFunctions::_bmm_out(const at::Tensor& self, const at::Tensor& mat2, bool deterministic, at::Tensor& result) {
  return NPUNativeFunctions::bmm_out(self, mat2, result);
}

} // namespace native
} // namespace at
