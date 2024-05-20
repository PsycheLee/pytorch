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

#ifndef __TORCH_NPU_MSPROF_TX__
#define __TORCH_NPU_MSPROF_TX__

#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUFunctions.h"
#include "torch_npu/csrc/framework/interface/MsProfilerInterface.h"
#include "torch_npu/csrc/framework/OpCommand.h"
#include "torch_npu/csrc/profiler/profiler_mgr.h"

namespace torch_npu {
namespace profiler {
typedef enum tagMarkResult {
    MARK_SUCCESS = 0          /**< success */
} markResult_t;

aclError profMark(const char *message, aclrtStream stream)
{
    aclError markRet = at_npu::native::AclProfilingMarkEx(message, strlen(message), stream);
    if (markRet == ACL_ERROR_PROF_MODULES_UNSUPPORTED) {
        NPU_LOGE("Failed to find function aclprofMarkEx");
        return MARK_SUCCESS;
    }
    return markRet;
}

void Mark(const char *message)
{
    if (!ProfilerMgr::GetInstance()->GetNpuTrace().load()) {
        return;
    }
    if (!ProfilerMgr::GetInstance()->GetMsprofTx().load()) {
        return;
    }
    RECORD_FUNCTION("mark_op", std::vector<c10::IValue>({}));
    c10::DeviceIndex device_id = -1;
    aclrtStream stream = c10_npu::getCurrentNPUStreamNoWait(device_id);
    auto mark_call = [message, stream]() -> int {
        return profMark(message, stream);
    };
    at_npu::native::OpCommand cmd;
    cmd.Name("mstx_mark_op");
    cmd.SetCustomHandler(mark_call);
    cmd.Run();
}

} // profiler
} // torch_npu

#endif
