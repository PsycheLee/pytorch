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

#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu {
namespace native {

auto check_and_trans_dim(const at::Tensor& self, at::IntArrayRef dim) {
  int64_t self_dim = self.dim();
  std::vector<int64_t> result_dim;
  for (int64_t i = 0; i < dim.size(); i++) {
      int64_t tmp_dim = c10::maybe_wrap_dim(dim[i], self_dim);
      result_dim.emplace_back(tmp_dim);
  }
  std::sort(result_dim.begin(), result_dim.end());
  return result_dim;
}

auto get_result_names(const at::Tensor& self, at::IntArrayRef dim, bool keepdim) {
  auto names = self.names();
  std::vector<at::Dimname> result_names;
  for (int64_t i = 0; i < names.size(); i++) {
    result_names.emplace_back(names[i]);
  }
  if (!keepdim) {
    for (int64_t i = dim.size() - 1; i >= 0; i--) {
      int64_t need_remove_dim = dim[i];
      result_names.erase(result_names.begin() + need_remove_dim);
    }
  }
  return result_names;
}

at::Tensor& var_after_npu_nocheckout(
    at::Tensor& var,
    const at::Tensor& self,
    const at::Tensor& mean_broadcast,
    at::IntArrayRef dim,
    bool unbiased,
    bool keepdim,
    int64_t correction) {
  bool if_std = false;
  OpCommand cmd;
  cmd.Name("ReduceStdV2Update")
      .Input(self)
      .Input(mean_broadcast)
      .Output(var)
      .Attr("dim", dim)
      .Attr("if_std", if_std)
      .Attr("unbiased", unbiased)
      .Attr("keepdim", keepdim)
      .Attr("correction", correction)
      .Run();
  return var;
}

int64_t get_shape_prod(const at::Tensor& self, at::IntArrayRef dim) {
  int64_t shape_prod = 1;
  if (self.dim() == 0) {
    shape_prod = 1;
  } else if (dim.size() == 0) {
    for (auto i = 0; i < self.dim(); i++) {
      shape_prod *= self.size(i);
    }
  } else {
    for(auto i = 0; i < dim.size(); i++) {
      shape_prod *= self.size(dim[i]);
    }
  }
  return shape_prod;
}

std::tuple<at::Tensor&, at::Tensor&> var_mean_compute(
    at::Tensor& variance,
    at::Tensor& mean,
    const at::Tensor& self,
    at::IntArrayRef dim,
    bool unbiased,
    bool keepdim,
    int64_t correction) {
  auto mean_output_size_keepdim = var_npu_output_size(self, dim, true);
  auto mean_output_size_not_keepkim = var_npu_output_size(self, dim, false);
  mean = at::mean(self, dim, false);
  NPUNativeFunctions::resize_(mean, mean_output_size_keepdim, c10::nullopt);
  at::Tensor mean_broadcast = NPUNativeFunctions::npu_broadcast(mean, self.sizes());
  if (!keepdim) {
    NPUNativeFunctions::resize_(mean, mean_output_size_not_keepkim, c10::nullopt);
  }
  auto shape_prod = get_shape_prod(self, dim);
  if (shape_prod == 0 || (shape_prod <= 1 && shape_prod <= correction)) {
    variance.fill_(NAN);
    return std::tuple<at::Tensor&, at::Tensor&>(variance, mean);
  }
  if (correction > 1 && shape_prod <= correction) {
    variance.fill_(INFINITY);
    return std::tuple<at::Tensor&, at::Tensor&>(variance, mean);
  }
  var_after_npu_nocheckout(variance, self, mean_broadcast, dim, unbiased, keepdim, correction);
  return std::tuple<at::Tensor&, at::Tensor&>(variance, mean);
}

std::tuple<at::Tensor&, at::Tensor&> var_mean_out_npu(
    at::Tensor& variance,
    at::Tensor& mean,
    const at::Tensor& self,
    at::IntArrayRef dim,
    bool unbiased,
    bool keepdim,
    int64_t correction) {
  c10::SmallVector<int64_t, N> dim_now =
      dim.empty() ? CalcuOpUtil::GetDimlistForTensor(self) : c10::SmallVector<int64_t, N>(dim);
  auto ori_type = self.scalar_type();

  TORCH_CHECK((ori_type == c10::ScalarType::Half || ori_type == c10::ScalarType::Float),
      "Var Mean only support float16 or float32 type.");
  TORCH_CHECK((variance.scalar_type() == mean.scalar_type() && variance.scalar_type() == ori_type),
      "mean's type and variance' type must be equal to input's type.");

  var_mean_compute(variance, mean, self, dim_now, unbiased, keepdim, correction);

  return std::tuple<at::Tensor&, at::Tensor&>(variance, mean);
}

at::Tensor& NPUNativeFunctions::var_out(
    const at::Tensor& self,
    at::OptionalIntArrayRef dim,
    c10::optional<int64_t> correction,
    bool keepdim,
    at::Tensor& var) {
  auto unbiased = !(correction.has_value() && correction.value() == 0);
  auto real_correction = correction.has_value() ? correction.value() : 1;
  // check and trans dim
  auto dim_now = check_and_trans_dim(self, dim.value_or(at::IntArrayRef{}));
  auto output_size = var_npu_output_size(self, dim_now, keepdim);

  // construct the output mean tensor of the NPU
  at::Tensor mean = OpPreparation::ApplyTensor(self, output_size);

  OpPreparation::CheckOut(
      {self},
      var,
      self,
      output_size);

  if (!NpuUtils::check_match(&var)) {
    at::Tensor contiguous_var = NpuUtils::format_contiguous(var);
    var_mean_out_npu(contiguous_var, mean, self, dim_now, unbiased, keepdim, real_correction);
    NpuUtils::format_fresh_view(var, contiguous_var);
  } else {
    var_mean_out_npu(var, mean, self, dim_now, unbiased, keepdim, real_correction);
  }
   return var;
}

at::Tensor& NPUNativeFunctions::var_out(
    const at::Tensor& self,
    at::DimnameList dim,
    bool unbiased,
    bool keepdim,
    at::Tensor& var) {
  return NPUNativeFunctions::var_out(self, dimnames_to_positions(self, dim),
      c10::make_optional<int64_t>({unbiased ? 1 : 0}), keepdim, var);
}

at::Tensor& NPUNativeFunctions::var_out(
    const at::Tensor& self,
    at::DimnameList dim,
    c10::optional<int64_t> correction,
    bool keepdim,
    at::Tensor& var) {
  return NPUNativeFunctions::var_out(self, dimnames_to_positions(self, dim), correction, keepdim, var);
}

at::Tensor& NPUNativeFunctions::var_out(
    const at::Tensor& self,
    at::OptionalIntArrayRef dim,
    bool unbiased,
    bool keepdim,
    at::Tensor& var) {
  return NPUNativeFunctions::var_out(self, dim,
      c10::make_optional<int64_t>({unbiased ? 1 : 0}), keepdim, var);
}

at::Tensor NPUNativeFunctions::var(
    const at::Tensor& self,
    at::OptionalIntArrayRef dim,
    c10::optional<int64_t> correction,
    bool keepdim) {
  auto real_correction = correction.has_value() ? correction.value() : 1;
  auto dim_now = check_and_trans_dim(self, dim.value_or(at::IntArrayRef{}));
  // calculate the output size
  auto output_size = var_npu_output_size(self, dim_now, keepdim);

  // construct the output tensor of the NPU
  at::Tensor variance = OpPreparation::ApplyTensor(self, output_size);

  // calculate the output result of the NPU
  NPUNativeFunctions::var_out(self, dim_now, real_correction, keepdim, variance);

  return variance;
}

at::Tensor NPUNativeFunctions::var(
    const at::Tensor& self,
    at::DimnameList dim,
    c10::optional<int64_t> correction,
    bool keepdim) {
  return NPUNativeFunctions::var(self, dimnames_to_positions(self, dim), correction, keepdim);
}

std::tuple<at::Tensor, at::Tensor> NPUNativeFunctions::var_mean(
    const at::Tensor& self,
    at::OptionalIntArrayRef dim,
    c10::optional<int64_t> correction,
    bool keepdim) {
  auto unbiased = !(correction.has_value() && correction.value() == 0);
  auto real_correction = correction.has_value() ? correction.value() : 1;
  auto dim_now = check_and_trans_dim(self, dim.value_or(at::IntArrayRef{}));
  // calculate the output size
  auto outputSize = var_npu_output_size(self, dim_now, keepdim);

  // construct the output tensor of the NPU
  at::Tensor variance = OpPreparation::ApplyTensor(self, outputSize);

  at::Tensor mean = OpPreparation::ApplyTensor(self, outputSize);

  // calculate the output result of the NPU
  var_mean_out_npu(variance, mean, self, dim_now, unbiased, keepdim, real_correction);

  return tuple<at::Tensor, at::Tensor>(variance, mean);
}

std::tuple<at::Tensor, at::Tensor> NPUNativeFunctions::var_mean(
    const at::Tensor& self,
    at::DimnameList dim,
    c10::optional<int64_t> correction,
    bool keepdim) {
  return NPUNativeFunctions::var_mean(self, dimnames_to_positions(self, dim), correction, keepdim);
}
} // namespace native
} // namespace at_npu
