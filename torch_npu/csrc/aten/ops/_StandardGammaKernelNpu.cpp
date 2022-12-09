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
#include "torch_npu/csrc/aten/NPUGeneratorImpl.h"

namespace at_npu {
namespace native {
at::Tensor NPUNativeFunctions::_standard_gamma(const at::Tensor &self, c10::optional<at::Generator> gen_) {
  auto shape = self.sizes();
  auto result = OpPreparation::ApplyTensor(self);
  auto gen = at::get_generator_or_default<NPUGeneratorImpl>(gen_, at_npu::detail::getDefaultNPUGenerator());
  auto pair = gen->philox_engine_inputs(10);
  const int64_t seed = pair.first;
  const int64_t seed2 = pair.second;
  OpCommand cmd;
  cmd.Name("RandomGamma")
      .Input(shape, at::kLong)
      .Input(self)
      .Output(result)
      .Attr("seed", seed)
      .Attr("seed2", seed2)
      .Run();
  return result;
}

} // namespace native
} // namespace at_npu