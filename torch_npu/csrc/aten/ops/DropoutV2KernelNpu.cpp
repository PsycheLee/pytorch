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

#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu {
namespace native {
using torch::autograd::AutogradContext;
using tensor_list = std::vector<at::Tensor>;

tuple<at::Tensor&, at::Tensor&, at::Tensor&> dropout_v2_out_nocheck(
    at::Tensor& mask,
    at::Tensor& new_seed,
    const at::Tensor& self,
    at::Tensor& seed,
    double p,
    at::Tensor& result) {

  OpCommand cmd;
  cmd.Name("DropoutV2")
      .Input(self)
      .Input(seed)
      .Output(result)
      .Output(mask)
      .Output(new_seed)
      .Attr("p", static_cast<float>(p))
      .Run();
  
  return tuple<at::Tensor&, at::Tensor&, at::Tensor&>(result, mask, new_seed);
}

tuple <at::Tensor, at::Tensor, at::Tensor> dropout_v2_npu(
    const at::Tensor& self, 
    at::Tensor& seed, 
    double p) {
  at::Tensor formatCastOfSelf = OpPreparation::CastBackToOriFormat(self);
  at::Tensor formatCastOfSeed = OpPreparation::CastBackToOriFormat(seed);
  
  at::Tensor result = OpPreparation::ApplyTensor(formatCastOfSelf);
  at::Tensor mask = OpPreparation::ApplyTensor(formatCastOfSelf, formatCastOfSeed.options());
  dropout_v2_out_nocheck(mask, formatCastOfSeed, formatCastOfSelf, formatCastOfSeed, p, result);
  NpuUtils::format_fresh_view(seed, formatCastOfSeed);
  return std::tuple<at::Tensor, at::Tensor, at::Tensor>(result, mask, seed);
}

at::Tensor& dropout_v2_backward_out_nocheck(
    const at::Tensor& self,
    const at::Tensor& mask,
    double p,
    at::Tensor& result) {
  
  OpCommand cmd;
  cmd.Name("MaskedScale")
      .Input(self)
      .Input(mask)
      .Output(result)
      .Attr("value",static_cast<float>(1./(1-p)))
      .Run();
  return result;
}

at::Tensor NPUNativeFunctions::npu_dropoutV2_backward(
    const at::Tensor& grad, 
    const at::Tensor& mask, 
    double p){
  TORCH_CHECK(grad.scalar_type() == at::ScalarType::Half ||
              grad.scalar_type() == at::ScalarType::Float,
              "grad's dtype only support fp16 or fp32 current");
  TORCH_CHECK(mask.scalar_type() == at::ScalarType::Half ||
              mask.scalar_type() == at::ScalarType::Float ||
              mask.scalar_type() == at::ScalarType::Char || 
              mask.scalar_type() == at::ScalarType::Byte,
              "mask's dtype should be float32, float16, or int8 and uint8" );
  TORCH_CHECK(grad.sizes() == mask.sizes(),
              "grad must be the same shape with mask");

  at::Tensor maskCopy = mask;
  if (maskCopy.scalar_type() == at::ScalarType::Byte){
    maskCopy = maskCopy.to(at::ScalarType::Half);
  }
  auto result = OpPreparation::ApplyTensor(grad);
  dropout_v2_backward_out_nocheck(grad, maskCopy, p, result);

  return result;
}

class NPUDropoutV2Function : public torch::autograd::Function<NPUDropoutV2Function> {
public:
  static tensor_list forward(AutogradContext *ctx,
    const at::Tensor& self, 
    at::Tensor& seed, 
    double p) {
    ctx->saved_data["p"] = p;
    at::AutoNonVariableTypeMode g;
    auto result = dropout_v2_npu(self, seed, p);
    auto mask = std::get<1>(result);
    ctx->save_for_backward({self, mask});
    tensor_list result_list = {std::get<0>(result), mask, std::get<2>(result)};
    return result_list;
  }

  static tensor_list backward(AutogradContext *ctx,
    tensor_list grad_outputs) {
    auto p = ctx->saved_data["p"].toDouble();
    auto saved = ctx->get_saved_variables();
    auto mask = saved[1];
    at::Tensor result = NPUNativeFunctions::npu_dropoutV2_backward(grad_outputs[0], mask, p);

    tensor_list output = {result,
                          at::Tensor(),
                          at::Tensor()};
    return output;
  }
};

std::tuple<at::Tensor, at::Tensor, at::Tensor> NPUNativeFunctions::npu_dropoutV2(
    const at::Tensor& self, 
    at::Tensor& seed, 
    double p) {
  auto output = NPUDropoutV2Function::apply(self, seed, p);
  std::tuple<at::Tensor, at::Tensor, at::Tensor> result(output[0], output[1], output[2]);
  return result;
}

} // namespace native
} // namespace at_npu
