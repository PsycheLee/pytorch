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

#include <limits.h>

#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/aten/NPUGeneratorImpl.h"

namespace at_npu {
namespace native {

at::Tensor& randn_out_npu_nocheck(
    at::Tensor& result, 
    c10::IntArrayRef size, 
    int64_t seed, 
    int64_t seed2) {
  OpCommand cmd;
  cmd.Name("RandomStandardNormal")
    .Input(size)
    .Output(result)
    .Attr("dtype", result.scalar_type())
    .Attr("seed", seed)
    .Attr("seed2", seed2)
    .Run();
  return result;
}

at::Tensor& NPUNativeFunctions::randn_out(
    c10::IntArrayRef size,
    at::Tensor& result) {
  auto gen = at_npu::detail::getDefaultNPUGenerator();
  auto pair = at::check_generator<NPUGeneratorImpl>(gen)->philox_engine_inputs(10);
  const int64_t seed = pair.first;
  const int64_t seed2 = pair.second;
  OpPreparation::CheckOut(
      {},
      result,
      result,
      size);
  randn_out_npu_nocheck(result, size, seed, seed2);
  return result;
}

at::Tensor& NPUNativeFunctions::randn_out(
    c10::IntArrayRef size, 
    c10::optional<at::Generator> gen_,
    at::Tensor& result) {
  auto gen = at::get_generator_or_default<NPUGeneratorImpl>(gen_, at_npu::detail::getDefaultNPUGenerator());
  auto pair = gen->philox_engine_inputs(10);
  const int64_t seed = pair.first;
  const int64_t seed2 = pair.second;
  OpPreparation::CheckOut(
      {},
      result,
      result,
      size);
  randn_out_npu_nocheck(result, size, seed, seed2);
  return result;
}

at::Tensor NPUNativeFunctions::randn(
    c10::IntArrayRef size, 
    c10::optional<at::ScalarType> dtype_opt,
    c10::optional<at::Layout> layout_opt,
    c10::optional<at::Device> device_opt,
    c10::optional<bool> pin_memory_opt) {
  auto device = device_or_default(device_opt);
  at::TensorOptions options;
  options = options.dtype(dtype_opt)
                 .layout(layout_opt)
                 .device(device)
                 .pinned_memory(pin_memory_opt);
  auto gen = at_npu::detail::getDefaultNPUGenerator();
  auto pair = at::check_generator<NPUGeneratorImpl>(gen)->philox_engine_inputs(10);
  const int64_t seed = pair.first;
  const int64_t seed2 = pair.second;
  at::Tensor result = OpPreparation::ApplyTensorWithFormat(size, options, ACL_FORMAT_ND);
  randn_out_npu_nocheck(result, size, seed, seed2);
  return result;
}

at::Tensor NPUNativeFunctions::randn(
    c10::IntArrayRef size, 
    c10::optional<at::Generator> gen_, 
    c10::optional<at::ScalarType> dtype_opt,
    c10::optional<at::Layout> layout_opt,
    c10::optional<at::Device> device_opt,
    c10::optional<bool> pin_memory_opt) {
  auto device = device_or_default(device_opt);
  at::TensorOptions options;
  options = options.dtype(dtype_opt)
                 .layout(layout_opt)
                 .device(device)
                 .pinned_memory(pin_memory_opt);
  auto gen = at::get_generator_or_default<NPUGeneratorImpl>(gen_, at_npu::detail::getDefaultNPUGenerator());
  auto pair = gen->philox_engine_inputs(10);
  const int64_t seed = pair.first;
  const int64_t seed2 = pair.second;
  at::Tensor result = OpPreparation::ApplyTensorWithFormat(size, options, ACL_FORMAT_ND);
  randn_out_npu_nocheck(result, size, seed, seed2);
  return result;
}

at::Tensor NPUNativeFunctions::randn(
    c10::IntArrayRef size, 
    c10::optional<at::DimnameList> names, 
    c10::optional<at::ScalarType> dtype_opt,
    c10::optional<at::Layout> layout_opt,
    c10::optional<at::Device> device_opt,
    c10::optional<bool> pin_memory_opt) {
  return NPUNativeFunctions::randn(size, dtype_opt, layout_opt, device_opt, pin_memory_opt);
}

at::Tensor NPUNativeFunctions::randn(
    c10::IntArrayRef size, 
    c10::optional<at::Generator> gen_, 
    c10::optional<at::DimnameList> names, 
    c10::optional<at::ScalarType> dtype_opt,
    c10::optional<at::Layout> layout_opt,
    c10::optional<at::Device> device_opt,
    c10::optional<bool> pin_memory_opt) {
  return NPUNativeFunctions::randn(size, gen_, dtype_opt, layout_opt, device_opt, pin_memory_opt);
}

} // namespace native
} // namespace at_npu