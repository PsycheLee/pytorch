// Copyright (c) 2022, Huawei Technologies.All rights reserved.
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
std::tuple<at::Tensor&, at::Tensor&, at::Tensor&> group_norm_out_npu_nocheck(
    const at::Tensor& self,
    const at::Tensor& gamma,
    const at::Tensor& beta,
    at::Tensor& y,
    at::Tensor& mean,
    at::Tensor& variance,
    int64_t group,
    double eps) {
  OpCommand cmd;
  cmd.Name("GroupNorm")
     .Input(self, "x")
     .Input(gamma, "gamma")
     .Input(beta, "beta")
     .Output(y, "y")
     .Output(mean, "mean")
     .Output(variance, "variance")
     .Attr("num_groups",group)
     .Attr("data_format",(string)"NCHW")
     .Attr("eps", static_cast<float>(eps))
     .Attr("is_training", true)
     .Run();
  return std::tie(y, mean, variance);
}

tuple<at::Tensor, at::Tensor, at::Tensor> NPUNativeFunctions::native_group_norm(
    const at::Tensor& self,
    const c10::optional<at::Tensor>& weight_opt,
    const c10::optional<at::Tensor>& bias_opt,
    int64_t N,
    int64_t C,
    int64_t HxW,
    int64_t group,
    double eps){
  const at::Tensor& weight = c10::value_or_else(weight_opt, [] {return at::Tensor();});
  const at::Tensor& bias = c10::value_or_else(bias_opt, [] {return at::Tensor();});
  at::Tensor Y = OpPreparation::ApplyTensor(self);
  at::Tensor mean = at::empty({N, group}, self.options());
  at::Tensor rstd = at::empty({N, group}, self.options());
  return group_norm_out_npu_nocheck(self, weight, bias, Y, mean, rstd, group, eps);
}

at::Tensor NPUNativeFunctions::group_norm(
    const at::Tensor& input,
    int64_t groupNum,
    const c10::optional<at::Tensor>& gamma_opt /* optional */,
    const c10::optional<at::Tensor>& beta_opt /* optional */,
    double eps,
    bool cudnn_enabled) {
  const int64_t N = input.size(0);
  const int64_t C = input.size(1);
  const at::Tensor& gamma = c10::value_or_else(gamma_opt, [] {return at::Tensor();});
  const at::Tensor& beta = c10::value_or_else(beta_opt, [] {return at::Tensor();});
  TORCH_CHECK(
      groupNum <= C && groupNum >= 1,
      "The value of num_group must be in the range of[1, C], but got group_num: ",
      groupNum,", C dims:",C);
  TORCH_CHECK(
      C % groupNum == 0,
      "Expected number of channels in input to be divisible by ",
      "groupNum, but got input of shape: ",
      input.sizes(), " and groupNum: ", groupNum);
  TORCH_CHECK(
      !gamma.defined() || (gamma.dim() == 1 && gamma.numel() == C),
      "Expected weight to be a vector of size equal to the number of ",
      "channels in input, but got weight of shape: ",
      gamma.sizes(), " and input of shape: ", input.sizes());
  TORCH_CHECK(
      !beta.defined() || (beta.dim() == 1 && beta.numel() == C),
      "Expected bias to be a vector of size equal to the number of ",
      "channels in input, but got bias of shape: ",
      beta.sizes(), " and input of shape: ", input.sizes());
  const auto input_shape = input.sizes();
  int64_t HxW = 1;
  for(int i = 2; i<input_shape.size();i++){
  	HxW = HxW * input.size(i);
  }
  const at::Tensor kEmpty;
  const auto& X = input.is_contiguous() ? input : input.contiguous();
  const auto& gamma_val = gamma.defined() ? gamma.contiguous() : kEmpty;
  const auto& beta_val = beta.defined() ? beta.contiguous() : kEmpty;
  TORCH_CHECK(!gamma_val.defined() || gamma_val.numel() == C);
  TORCH_CHECK(!beta_val.defined() || beta_val.numel() == C);
  return std::get<0>(
      NPUNativeFunctions::native_group_norm(X, gamma_val, beta_val, N, C, HxW, groupNum, eps));
}
} // namespace native
} // namespace at_npu
