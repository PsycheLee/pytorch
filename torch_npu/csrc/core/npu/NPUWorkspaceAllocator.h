#pragma once

#include <c10/core/Allocator.h>
#include "torch_npu/csrc/core/npu/NPUMacros.h"

namespace c10_npu {
namespace NPUWorkspaceAllocator {

c10::Allocator* get();
void init();
C10_NPU_EXPORT void emptyCache(bool check_error = true);

} // namespace NPUWorkspaceAllocator

namespace NPUFakeAllocator {

class NpuFakeAllocator : public c10::Allocator {
public:
    c10::DeleterFnPtr raw_deleter(void* ptr) const
    {
        return nullptr;
    }
    c10::DataPtr allocate(size_t size) const override
    {
    }
};

c10::Allocator* get();

} // namespace NPUFakeAllocator
} // namespace c10_npu
