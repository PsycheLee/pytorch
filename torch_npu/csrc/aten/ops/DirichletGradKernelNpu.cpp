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

 at::Tensor NPUNativeFunctions::_dirichlet_grad(const at::Tensor &x, const at::Tensor &alpha, const at::Tensor &total)
        {
            auto outputSize = input_same_output_size(x);
            at::Tensor result = OpPreparation::ApplyTensor(x, outputSize);
            OpCommand cmd;
            cmd.Name("DirichletGrad")
                .Input(x)
                .Input(alpha)
                .Input(total)
                .Output(result)
                .Run();
            return result;
        }

} // namespace native
} // namespace at_npu