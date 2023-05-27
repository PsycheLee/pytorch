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

#include <ATen/Tensor.h>
#include <c10/util/SmallVector.h>

#include "torch_npu/csrc/core/npu/register/OptionsManager.h"
#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/core/NPUBridge.h"

namespace at_npu {
namespace native {

std::vector<at::Tensor>  NPUNativeFunctions::_foreach_add(at::TensorList tensors, const at::Scalar & scalar)
{
    std::vector<at::Tensor> results;
    std::vector<at::Tensor> inputtensors;
    for (int64_t i = 0; i < tensors.size(); ++i) {
        inputtensors.emplace_back(std::move(tensors[i]));
    }
    for (auto &input : inputtensors) {
        results.emplace_back(NPUNativeFunctions::add(input, scalar, 1.0));
    }
    return results;
}
std::vector<at::Tensor>  NPUNativeFunctions::_foreach_add(at::TensorList tensors1, at::TensorList tensors2, const at::Scalar & alpha)
{
    TORCH_CHECK((tensors1.size() == tensors2.size()), "Tensor lists must have the same number of tensors, got ", tensors1.size(),
      " and ", tensors2.size());
    std::vector<at::Tensor> results;
    std::vector<at::Tensor> inputtensors1;
    std::vector<at::Tensor> inputtensors2;
    for (int64_t i = 0; i < tensors1.size(); ++i) {
        inputtensors1.emplace_back(std::move(tensors1[i]));
        inputtensors2.emplace_back(std::move(tensors2[i]));
    }

    for (int64_t i = 0; i < inputtensors1.size(); ++i) {
        results.emplace_back(NPUNativeFunctions::add(inputtensors1[i], inputtensors2[i], alpha));
    }

    return results;
}
std::vector<at::Tensor>  NPUNativeFunctions::_foreach_add(at::TensorList tensors, at::ArrayRef<at::Scalar> scalars)
{
    TORCH_CHECK((tensors.size() == scalars.size()), "Tensor list must have same number of elements as scalar list.");
    std::vector<at::Tensor> results;
    std::vector<at::Tensor> inputtensors;
    std::vector<at::Scalar> inputscalars;
    for (int64_t i = 0; i < tensors.size(); ++i) {
        inputtensors.emplace_back(std::move(tensors[i]));
    }
    for (int64_t i = 0; i < scalars.size(); ++i) {
        inputscalars.emplace_back(std::move(scalars[i]));
    }

    for (int64_t i = 0; i < inputtensors.size(); ++i) {
        results.emplace_back(NPUNativeFunctions::add(inputtensors[i], inputscalars[i], 1.0));
    }

    return results;
}

void  NPUNativeFunctions::_foreach_add_(at::TensorList self, const at::Scalar & scalar)
{
    std::vector<at::Tensor> inputtensors;
    for (int64_t i = 0; i < self.size(); ++i) {
        inputtensors.emplace_back(std::move(self[i]));
    }
    for (int64_t i = 0; i < inputtensors.size(); ++i) {
        NPUNativeFunctions::add_(inputtensors[i], scalar, 1.0);
    }
}

void  NPUNativeFunctions::_foreach_add_(at::TensorList self, at::TensorList other, const at::Scalar & alpha)
{
    TORCH_CHECK((self.size() == other.size()), "Tensor lists must have the same number of tensors, got ", self.size(),
      " and ", other.size());
    std::vector<at::Tensor> inputtensors1;
    std::vector<at::Tensor> inputtensors2;
    for (int64_t i = 0; i < self.size(); ++i) {
        inputtensors1.emplace_back(std::move(self[i]));
        inputtensors2.emplace_back(std::move(other[i]));
    }
    for (int64_t i = 0; i < inputtensors1.size(); ++i) {
        NPUNativeFunctions::add_(inputtensors1[i], inputtensors2[i], alpha);
    }
}

void  NPUNativeFunctions::_foreach_add_(at::TensorList self, at::ArrayRef<at::Scalar> scalars)
{
    TORCH_CHECK((self.size() == scalars.size()), "Tensor list must have same number of elements as scalar list.");
    std::vector<at::Tensor> inputtensors;
    std::vector<at::Scalar> inputscalars;
    for (int64_t i = 0; i < self.size(); ++i) {
        inputtensors.emplace_back(std::move(self[i]));
    }
    for (int64_t i = 0; i < scalars.size(); ++i) {
        inputscalars.emplace_back(std::move(scalars[i]));
    }
    for (int64_t i = 0; i < inputtensors.size(); ++i) {
        NPUNativeFunctions::add_(inputtensors[i], inputscalars[i], 1.0);
    }
}

} // namespace native
} // namespace at_npu