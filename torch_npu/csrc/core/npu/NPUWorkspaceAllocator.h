#pragma once

#include <c10/core/Allocator.h>
#include "torch_npu/csrc/core/npu/NPUMacros.h"

namespace c10_npu {
namespace NPUWorkspaceAllocator {

c10::Allocator* get();
void init();
C10_NPU_EXPORT void emptyCache(bool check_error = true);

} // namespace NPUWorkspaceAllocator
} // namespace c10_npu
