// Copyright (c) 2020 Huawei Technologies Co., Ltd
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
#include "torch_npu/csrc/framework/interface/HcclInterface.h"
#include "torch_npu/csrc/core/npu/NPUException.h"
#include "torch_npu/csrc/core/npu/register/FunctionLoader.h"

namespace at_npu {
namespace native {
#undef LOAD_FUNCTION
#define LOAD_FUNCTION(funcName) \
  REGISTER_FUNCTION(libhccl, funcName)
#undef GET_FUNC
#define GET_FUNC(funcName) \
  GET_FUNCTION(libhccl, funcName)

REGISTER_LIBRARY(libhccl)
LOAD_FUNCTION(HcclSetConfig)


extern HcclResult HcclSetConfigFace(HcclConfig config, HcclConfigValue configValue) {
    typedef HcclResult (*HcclSetConfigFace)(HcclConfig config, HcclConfigValue configValue);
    static HcclSetConfigFace func = nullptr;
    if (func == nullptr)
    {
        func = (HcclSetConfigFace)GET_FUNC(HcclSetConfig);
    }
    TORCH_CHECK(func, "Failed to find function ", "HcclSetConfig");
    return func(config, configValue);
}
} // namespace native
} // namespace at_npu