// Copyright (c) 2023 Huawei Technologies Co., Ltd
// Copyright (c) 2013, Facebook CORPORATION.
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

#include "torch_npu/csrc/aten/ops/op_api/op_api_common.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/aten/NPUNativeOpApiFunctions.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu {
namespace native {

at::Tensor& NPUNativeOpApiFunctions::sin_out(const at::Tensor& self, at::Tensor& result) {
    OpPreparation::CheckOut(
        {self}, result, self);
    DO_COMPATIBILITY(aclnnSin,
        NPUNativeFunctions::sin_out(self, result));
    if (result.dtype() == at::kByte || result.dtype() == at::kChar || result.dtype() == at::kBool ||
        result.dtype() == at::kShort) {
        TORCH_CHECK(false, "result dtype can't be cast to the desired output type. \n");
        return result;
    }
    EXEC_NPU_CMD(aclnnSin, self, result);
    return result;
}

at::Tensor& NPUNativeOpApiFunctions::sin_(at::Tensor& self) {
    DO_COMPATIBILITY(aclnnInplaceSin,
        NPUNativeFunctions::sin_out(self));
    if (self.dtype() == at::kByte || self.dtype() == at::kChar || self.dtype() == at::kBool ||
        self.dtype() == at::kShort) {
        TORCH_CHECK(false, "result dtype can't be cast to the desired output type. \n");
        return self;
    }

    EXEC_NPU_CMD(aclnnInplaceSin, self);
    return self;
}

at::Tensor NPUNativeOpApiFunctions::sin(const at::Tensor& self) {
    auto outputSize = self.sizes();
    auto format = CalcuOpUtil::GetTensorNpuFormat(self);
    auto outDtype = self.dtype();
    DO_COMPATIBILITY(aclnnSin,
        NPUNativeFunctions::sin_out(self, result));
    if (self.dtype() == at::kByte || self.dtype() == at::kChar || self.dtype() == at::kBool ||
        self.dtype() == at::kShort) {
        outDtype = at::kFloat;
    }

    at::Tensor result = OpPreparation::ApplyTensorWithFormat(outputSize, self.options().dtype(outDtype), format);
    EXEC_NPU_CMD(aclnnSin, self, result);
    
    return result;
}

} // namespace native
} // namespace at_npu
