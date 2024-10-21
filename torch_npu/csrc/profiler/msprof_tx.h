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

aclError profMark(const char *message, aclrtStream stream);

void profMarkOnHost(const char* message);

void Mark(const char *message);

void MarkWithStream(const char* message, aclrtStream stream);

void MarkOnHost(const char* message);
} // profiler
} // torch_npu

#endif
