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

#include "torch_npu/csrc/framework/OpCommand.h"
#include "torch_npu/csrc/framework/utils/KernelNpuOutputSize.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/aten/NPUGeneratorImpl.h"

namespace at_npu {
namespace native {

at::Tensor& binomial_out_npu_nocheck(
    at::Tensor& result,
    const at::Tensor& count,
    const at::Tensor& prob,
    c10::optional<at::Generator> generator) {

  TORCH_CHECK(count.scalar_type() == at::ScalarType::Float || count.scalar_type() == at::ScalarType::Double ||
      count.scalar_type() == at::ScalarType::Half, "only support float32 and float64");
  
  auto options = at::TensorOptions(at_npu::key::NativeDeviceType).dtype(at::kInt);
  auto gen = at::get_generator_or_default<NPUGeneratorImpl>(generator, at_npu::detail::getDefaultNPUGenerator());
  auto pair = gen->philox_engine_inputs(10);
  const int64_t seed1 = pair.first;
  const int64_t seed2 = pair.second;
  at::SmallVector<int64_t, N> seeds = {seed1, seed2};
  at::Tensor seed = at::tensor(seeds, options);
  at::Tensor shape = at::tensor(result.sizes(), options);

  OpCommand cmd;
  cmd.Name("StatelessRandomBinomial")
    .Input(shape)
    .Input(seed)
    .Input(count)
    .Input(prob)
    .Output(result)
    .Attr("dtype", result.scalar_type())
    .Run();
  return result;
}

at::Tensor NPUNativeFunctions::binomial(
    const at::Tensor& count,
    const at::Tensor& prob,
    c10::optional<at::Generator> generator){
  auto shape = array_to_small_vector(count.sizes());
  at::Tensor result = OpPreparation::ApplyTensorWithFormat(
      shape, count.options(), CalcuOpUtil::get_tensor_npu_format(count));
  binomial_out_npu_nocheck(result, count, prob, generator);
  return result;
}
} // namespace native
} // namespace at_npu
