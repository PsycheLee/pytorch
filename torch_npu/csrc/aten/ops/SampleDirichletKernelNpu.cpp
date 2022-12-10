// Copyright (c) 2022 Huawei Technologies Co., Ltd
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

#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/aten/NPUGeneratorImpl.h"

namespace at_npu {
namespace native {

at::Tensor& _sample_dirichlet_npu(const at::Tensor& self, c10::optional<at::Generator> gen, at::Tensor& result) {
  auto gen_ = at::get_generator_or_default<NPUGeneratorImpl>(gen, at_npu::detail::getDefaultNPUGenerator());
  auto seed = gen_->current_seed();
  OpCommand cmd;
  cmd.Name("SampleDirichlet")
    .Input(self)
    .Output(result)
    .Attr("seed", static_cast<int64_t>(seed))
    .Run();

  return result;
}

at::Tensor NPUNativeFunctions::_sample_dirichlet(const at::Tensor& self, c10::optional<at::Generator> gen) {
  at::Tensor result =  OpPreparation::ApplyTensor(self);
  _sample_dirichlet_npu(self, gen, result);

  return result;
}

} // namespace native
} // namespace at_npu
