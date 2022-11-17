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
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu {
namespace native {

at::Tensor& binomial_out_npu_nocheck(
    at::Tensor& result,
    const at::Tensor& count,
    const at::Tensor& prob,
    c10::optional<at::Generator> generator) {

  auto gen = at::get_generator_or_default<NPUGeneratorImpl>(gen_, at_npu::detail::getDefaultNPUGenerator());
  auto pair = gen->philox_engine_inputs(10);
  const int64_t seed = pair.first;
  const int64_t offset = pair.second;
  auto shape = count.sizes();
  int64_t dtype = 0; 

  TORCH_CHECK(count.scalar_type() == at::ScalarType::Float || count.scalar_type() == at::ScalarType::Double,
      "only support float32 and float64");

  if (count.scalar_type() == at::ScalarType::Double) {
    dtype = 11;
  }

  OpCommand cmd;
  cmd.Name("StatelessRandomBinomial")
    .Input(shape)
    .Input(seed)
    .Input(count)
    .Input(prob)
    .Output(result)
    .Attr("dtype", dtype)
    .Run();
  return result;
}

at::Tensor NPUNativeFunctions::binomial(
    const at::Tensor& count,
    const at::Tensor& prob,
    c10::optional<at::Generator> generator){
  auto shape = array_to_small_vector(count.sizes());
  at::Tensor result = OpPreparation::ApplyTensor(count));
  binomial_out_npu_nocheck(result, count, prob, generator);
  return result;
}
} // namespace native
} // namespace at_npu
