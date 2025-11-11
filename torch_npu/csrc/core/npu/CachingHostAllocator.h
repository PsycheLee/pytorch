#pragma once

#include <c10/core/Allocator.h>
#include <c10/util/SmallVector.h>

#include "torch_npu/csrc/core/npu/NPUMacros.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUException.h"
#include <third_party/acl/inc/acl/acl.h>
#include <third_party/acl/inc/acl/acl_rt.h>

#include <c10/core/DeviceGuard.h>
#include <ATen/DeviceGuard.h>
#include <ATen/Utils.h>

#include <ATen/core/CachingHostAllocator.h>
#include <c10/util/Deprecated.h>

#include "torch_npu/csrc/core/npu/NPUFunctions.h"
#include "torch_npu/csrc/core/npu/sys_ctrl/npu_sys_ctrl.h"

/**
 * Attention:
 * since 2.6+ - 2.10 current pytorch version CachingHostAllocator all stats are private
 * we cannot access them directly , so we cannot override the base class
 * 
 */

namespace at_npu::native {

void innerInitNPU();

bool ptr_exist(void* ptr);

inline TORCH_NPU_API c10::Allocator* getCachingHostAllocator() {
    return at::getHostAllocator(at::kPrivateUse1);
}

// the args is changed compared to torch_npu 2.1.0, in order to align with pytorch style, we no longer accept aclMemcpyKind
// check the usage in CopyKernel.cpp and CopyKernelOpApi.cpp for details
inline TORCH_NPU_API aclError CachingHostAllocator_recordEvent(void* ptr, void* ctx, aclrtMemcpyKind kind,c10_npu::NPUStream stream) {
    
    // Sync when host memory is allocated by malloc
    if (!at_npu::native::ptr_exist(ptr)) {
        aclError error = c10_npu::acl::AclrtSynchronizeStreamWithTimeout(stream);
            if (error != ACL_ERROR_NONE) {
                CHECK_AND_THROW_ERROR_WITH_SPECIFIC_MESSAGE(error);
                C10_NPU_SHOW_ERR_MSG();
                AT_ERROR("ACL stream synchronize failed.");
                return error;
            }
        return ACL_ERROR_NONE;
    }

    // use the result for further check 
    bool result = at::getHostAllocator(at::kPrivateUse1)->record_event(ptr, ctx, stream.unwrap());
    return ACL_ERROR_NONE;
}

// Releases cached pinned memory allocations via npuHostFree
inline TORCH_NPU_API void CachingHostAllocator_emptyCache() {
    return at::getHostAllocator(at::kPrivateUse1)->empty_cache();
}

inline TORCH_CUDA_CPP_API at::DataPtr HostAlloc(size_t size) {
    return at::getHostAllocator(at::kPrivateUse1)->allocate(size);
}

inline TORCH_NPU_API bool CachingHostAllocator_isPinned(void* ptr) {
    return at_npu::native::ptr_exist(ptr);
}

inline TORCH_NPU_API c10::Allocator* getPinnedMemoryAllocator() {
    at_npu::native::innerInitNPU();
    return at::getHostAllocator(at::kPrivateUse1);
}

inline TORCH_CUDA_CPP_API at::HostStats CachingHostAllocator_getStats() {
    return at::getHostAllocator(at::kPrivateUse1)->get_stats();
}

inline TORCH_CUDA_CPP_API void CachingHostAllocator_resetAccumulatedStats() {
    return at::getHostAllocator(at::kPrivateUse1)->reset_accumulated_stats();
}

inline TORCH_CUDA_CPP_API void CachingHostAllocator_resetPeakStats() {
    return at::getHostAllocator(at::kPrivateUse1)->reset_peak_stats();
}

} // namespace at_npu::native
