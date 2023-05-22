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

std::vector<at::Tensor>  NPUNativeFunctions::_foreach_addcmul(at::TensorList input, at::TensorList tensor1, at::TensorList tensor2, const at::Scalar & value)
{
    TORCH_CHECK((input.size() == tensor1.size()), "Tensor lists must have the same number of tensors, got ", input.size(), " and ", tensor1.size());
    TORCH_CHECK((tensor1.size() == tensor2.size()), "Tensor lists must have the same number of tensors, got ", tensor1.size(), " and ", tensor2.size());
    std::vector<at::Tensor> results;
    std::vector<at::Tensor> inputtensors1;
    std::vector<at::Tensor> inputtensors2;
    std::vector<at::Tensor> inputtensors3;
    for (int64_t i = 0; i < input.size(); ++i) {
        inputtensors1.emplace_back(std::move(input[i]));
        inputtensors2.emplace_back(std::move(tensor1[i]));
        inputtensors3.emplace_back(std::move(tensor2[i]));
    }

    for (int64_t i = 0; i < inputtensors1.size(); ++i) {
        results.emplace_back(NPUNativeFunctions::addcmul(inputtensors1[i], inputtensors2[i], inputtensors3[i], value));
    }

    return results;
}
std::vector<at::Tensor>  NPUNativeFunctions::_foreach_addcmul(at::TensorList input, at::TensorList tensor1, at::TensorList tensor2, at::ArrayRef<at::Scalar> scalars)
{
    TORCH_CHECK((input.size() == tensor1.size()), "Tensor lists must have the same number of tensors, got ", input.size(), " and ", tensor1.size());
    TORCH_CHECK((tensor1.size() == tensor2.size()), "Tensor lists must have the same number of tensors, got ", tensor1.size(), " and ", tensor2.size());
    TORCH_CHECK((tensor2.size() == scalars.size()), "Tensor list must have same number of elements as scalar list, got ", tensor2.size(), " and ", scalars.size());
    std::vector<at::Tensor> results;
    std::vector<at::Tensor> inputtensors1;
    std::vector<at::Tensor> inputtensors2;
    std::vector<at::Tensor> inputtensors3;
    std::vector<at::Scalar> inputscalars;
    for (int64_t i = 0; i < input.size(); ++i) {
        inputtensors1.emplace_back(std::move(input[i]));
        inputtensors2.emplace_back(std::move(tensor1[i]));
        inputtensors3.emplace_back(std::move(tensor2[i]));
        inputscalars.emplace_back(std::move(scalars[i]));
    }

    for (int64_t i = 0; i < inputtensors1.size(); ++i) {
        results.emplace_back(NPUNativeFunctions::addcmul(inputtensors1[i], inputtensors2[i], inputtensors3[i], inputscalars[i]));
    }

    return results;
}
void  NPUNativeFunctions::_foreach_addcmul_(at::TensorList self, at::TensorList tensor1, at::TensorList tensor2, const at::Scalar & value)
{
    TORCH_CHECK((self.size() == tensor1.size()), "Tensor lists must have the same number of tensors, got ", self.size(), " and ", tensor1.size());
    TORCH_CHECK((tensor1.size() == tensor2.size()), "Tensor lists must have the same number of tensors, got ", tensor1.size(), " and ", tensor2.size());
    std::vector<at::Tensor> inputtensors1;
    std::vector<at::Tensor> inputtensors2;
    std::vector<at::Tensor> inputtensors3;
    for (int64_t i = 0; i < self.size(); ++i) {
        inputtensors1.emplace_back(std::move(self[i]));
        inputtensors2.emplace_back(std::move(tensor1[i]));
        inputtensors3.emplace_back(std::move(tensor2[i]));
    }
    for (int64_t i = 0; i < self.size(); ++i) {
        NPUNativeFunctions::addcmul_(inputtensors1[i], inputtensors2[i], inputtensors3[i], value);
    }
}
void  NPUNativeFunctions::_foreach_addcmul_(at::TensorList self, at::TensorList tensor1, at::TensorList tensor2, at::ArrayRef<at::Scalar> scalars)
{
    TORCH_CHECK((self.size() == tensor1.size()), "Tensor lists must have the same number of tensors, got ", self.size(), " and ", tensor1.size());
    TORCH_CHECK((tensor1.size() == tensor2.size()), "Tensor lists must have the same number of tensors, got ", tensor1.size(), " and ", tensor2.size());
    TORCH_CHECK((tensor2.size() == scalars.size()), "Tensor list must have same number of elements as scalar list, got ", tensor2.size(), " and ", scalars.size());
    std::vector<at::Tensor> inputtensors1;
    std::vector<at::Tensor> inputtensors2;
    std::vector<at::Tensor> inputtensors3;
    std::vector<at::Scalar> inputscalars;
    for (int64_t i = 0; i < self.size(); ++i) {
        inputtensors1.emplace_back(std::move(self[i]));
        inputtensors2.emplace_back(std::move(tensor1[i]));
        inputtensors2.emplace_back(std::move(tensor2[i]));
        inputscalars.emplace_back(std::move(scalars[i]));
    }
    for (int64_t i = 0; i < self.size(); ++i) {
        NPUNativeFunctions::addcmul_(inputtensors1[i], inputtensors2[i], inputtensors3[i], inputscalars[i]);
    }
}

} // namespace native
} // namespace at_npu