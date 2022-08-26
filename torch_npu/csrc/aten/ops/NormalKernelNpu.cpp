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

#include "torch_npu/csrc/framework/utils/KernelNpuOutputSize.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/aten/NPUGeneratorImpl.h"

namespace at_npu {
namespace native {

at::Tensor &normal_out_npu_nocheck(
    const at::Tensor &mean,
    const at::Tensor &std, 
    at::Tensor &result) {
  at::Tensor result_norm = OpPreparation::ApplyTensor(mean);
  at::Tensor result_mul = OpPreparation::ApplyTensor(mean);

  const auto gen = at_npu::detail::getDefaultNPUGenerator();
  auto pair = at::check_generator<NPUGeneratorImpl>(gen)->philox_engine_inputs(10);
  const int64_t seed = pair.first;
  const int64_t offset = pair.second;
  at::SmallVector<int64_t, N> key = {seed};
  at::SmallVector<int64_t, N> counter = {0, offset};

  OpCommand cmd_norm, cmd_mul, cmd_add;

  cmd_norm.Name("StatelessRandomNormalV2")
      .Input(mean.sizes(), at::kLong, CompileType::MEMORY_HOST_COMPILE_INDEPENDENT)
      .InputForUint64(key, CompileType::MEMORY_HOST_COMPILE_INDEPENDENT)
      .InputForUint64(counter, CompileType::MEMORY_HOST_COMPILE_INDEPENDENT)
      .Input(at::Scalar(1), at::ScalarType::Int)
      .Output(result_norm)
      .Attr("dtype", mean.scalar_type())
      .Run();

  cmd_mul.Name("Mul")
      .Input(result_norm)
      .Input(std)
      .Output(result_mul)
      .Run();

  cmd_add.Name("Add")
      .Input(result_mul)
      .Input(mean)
      .Output(result)
      .Run();

  return result;
}

at::Tensor &NPUNativeFunctions::normal_out(
    const at::Tensor &mean, 
    double std, 
    c10::optional<at::Generator> generator,
    at::Tensor &result) {
  TORCH_CHECK(std > 0.0, "normal_ expects std > 0.0, but found std=", std);
  at::Tensor std_tensor =
      OpPreparation::ApplyTensorWithSizes(mean.sizes(), mean.options());
  std_tensor.fill_(std);

  OpPreparation::CheckOut({mean, std_tensor}, result, ACL_FORMAT_ND,
                          mean.scalar_type(), mean.sizes());
  normal_out_npu_nocheck(mean, std_tensor, result);
  return result;
}

at::Tensor &NPUNativeFunctions::normal_out(
    double mean, 
    const at::Tensor &std, 
    c10::optional<at::Generator> generator,
    at::Tensor &result) {
  at::Tensor mean_tensor =
      OpPreparation::ApplyTensorWithSizes(std.sizes(), std.options());
  mean_tensor.fill_(mean);

  OpPreparation::CheckOut({mean_tensor, std}, result, ACL_FORMAT_ND,
                          mean_tensor.scalar_type(), mean_tensor.sizes());
  normal_out_npu_nocheck(mean_tensor, std, result);
  return result;
}

at::Tensor &NPUNativeFunctions::normal_out(
    const at::Tensor &mean, 
    const at::Tensor &std,
    c10::optional<at::Generator> generator, 
    at::Tensor &result) {
  TORCH_CHECK(mean.sizes() == std.sizes(),
              "the shape of mean and std must same");
  TORCH_CHECK(mean.scalar_type() == std.scalar_type(),
              "the type of mean and std must same");
  OpPreparation::CheckOut({mean, std}, result, ACL_FORMAT_ND,
                          mean.scalar_type(), mean.sizes());
  normal_out_npu_nocheck(mean, std, result);
  return result;
}

at::Tensor &NPUNativeFunctions::normal_out(
    double mean, 
    double std, 
    at::IntArrayRef size,
    c10::optional<at::Generator> generator, 
    at::Tensor &result) {
  TORCH_CHECK(std > 0.0, "normal_ expects std > 0.0, but found std=", std);
  at::Tensor mean_tensor =
      OpPreparation::ApplyTensorWithSizes(size, result.options());
  at::Tensor std_tensor =
      OpPreparation::ApplyTensorWithSizes(size, result.options());

  mean_tensor.fill_(mean);
  std_tensor.fill_(std);
  OpPreparation::CheckOut({mean_tensor, std_tensor}, result, ACL_FORMAT_ND,
                          mean_tensor.scalar_type(), mean_tensor.sizes());
  normal_out_npu_nocheck(mean_tensor, std_tensor, result);
  return result;
}

at::Tensor NPUNativeFunctions::normal(
    const at::Tensor &mean, 
    double std,
    c10::optional<at::Generator> generator) {
  at::Tensor result = OpPreparation::ApplyTensor(mean);
  NPUNativeFunctions::normal_out(mean, std, generator, result);

  return result;
}

at::Tensor NPUNativeFunctions::normal(
    double mean, 
    const at::Tensor &std,
    c10::optional<at::Generator> generator) {
  at::Tensor result = OpPreparation::ApplyTensor(std);
  NPUNativeFunctions::normal_out(mean, std, generator, result);

  return result;
}

at::Tensor NPUNativeFunctions::normal(
    const at::Tensor &mean,
    const at::Tensor &std,
    c10::optional<at::Generator> generator) {
  at::Tensor result = OpPreparation::ApplyTensor(mean);
  NPUNativeFunctions::normal_out(mean, std, generator, result);

  return result;
}

at::Tensor NPUNativeFunctions::normal(
    double mean, double std,
    at::IntArrayRef size,
    c10::optional<at::Generator> generator,
    c10::optional<at::ScalarType> dtype_opt,
    c10::optional<c10::Layout> layout_opt,
    c10::optional<c10::Device> device_opt,
    c10::optional<bool> pin_memory_opt) {
  // construct the output tensor of the NPU
  at::Tensor result = NPUNativeFunctions::empty_with_format(
      size, dtype_opt, layout_opt, device_opt, pin_memory_opt, ACL_FORMAT_ND);

  // calculate the output result of the NPU
  NPUNativeFunctions::normal_out(mean, std, size, generator, result);

  return result;
}

at::Tensor &NPUNativeFunctions::normal_(
    at::Tensor &self, 
    double mean, 
    double std,
    c10::optional<at::Generator> generator) {
  OpPreparation::CheckMemory({self}, {self});
  if (!NpuUtils::check_match(&self)) {
    at::Tensor contiguousSelf = NpuUtils::format_contiguous(self);
    at::Tensor result = NPUNativeFunctions::normal_out(
        mean, std, contiguousSelf.sizes(), generator, contiguousSelf);
    NpuUtils::format_fresh_view(self, result);
  } else {
    NPUNativeFunctions::normal_out(mean, std, self.sizes(), generator, self);
  }

  return self;
}

}  // namespace native
}  // namespace at_npu
