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

namespace at_npu::native {

void innerInitNPU();

C10_DEPRECATED_MESSAGE("getCachingHostAllocator is deprecated. Please use at::getHostAllocator(at::kPrivateUse1) instead.")
inline TORCH_NPU_API c10::Allocator* getCachingHostAllocator() {
    at_npu::native::innerInitNPU();
    return at::getHostAllocator(at::kPrivateUse1);
}

// the args is changed compared to torch_npu 2.1.0, in order to align with pytorch style, we no longer accept aclMemcpyKind
// check the usage in CopyKernel.cpp and CopyKernelOpApi.cpp for details
C10_DEPRECATED_MESSAGE("CachingHostAllocator_recordEvent is deprecated. Please use at::getHostAllocator(at::kPrivateUse1)->record_event() instead.")
inline TORCH_NPU_API bool CachingHostAllocator_recordEvent(void* ptr, void* ctx, c10_npu::NPUStream stream) {
    return at::getHostAllocator(at::kPrivateUse1)->record_event(ptr, ctx, stream.unwrap());
}

// Releases cached pinned memory allocations via npuHostFree
C10_DEPRECATED_MESSAGE("CachingHostAllocator_emptyCache is deprecated. Please use at::getHostAllocator(at::kPrivateUse1)->emptyCache() instead.")
inline TORCH_NPU_API void CachingHostAllocator_emptyCache() {
    return at::getHostAllocator(at::kPrivateUse1)->empty_cache();
}

C10_DEPRECATED_MESSAGE("HostAlloc is deprecated. Please use at::getHostAllocator(at::kPrivateUse1)->allocate(...) instead.")
inline TORCH_CUDA_CPP_API at::DataPtr HostAlloc(size_t size) {
    return at::getHostAllocator(at::kPrivateUse1)->allocate(size);
}

inline TORCH_NPU_API bool CachingHostAllocator_isPinned(void* ptr) {
    at_npu::native::innerInitNPU();
    if (c10_npu::GetLocalDevice() < 0) {
        c10_npu::SetCurrentDevice();
    }
    aclrtPtrAttributes attr = {};
    aclError err = aclrtPointerGetAttributes(ptr, &attr);
    if (err != 0) {
        return false;
    }
    return attr.location.type == ACL_MEM_LOCATION_TYPE_HOST;
}

inline TORCH_NPU_API at::HostAllocator* getPinnedMemoryAllocator() {
    at_npu::native::innerInitNPU();
    return at::getHostAllocator(at::kPrivateUse1);
}

C10_DEPRECATED_MESSAGE(
    "getCachingHostAllocator is deprecated. Please use at::getHostAllocator(at::kPrivateUse1)->get_stats() instead.")
inline TORCH_CUDA_CPP_API at::HostStats CachingHostAllocator_getStats() {
    return at::getHostAllocator(at::kPrivateUse1)->get_stats();
}

C10_DEPRECATED_MESSAGE(
    "CachingHostAllocator_resetAccumulatedStats is deprecated. Please use at::getHostAllocator(at::kPrivateUse1)->reset_accumulated_stats() instead.")
inline TORCH_CUDA_CPP_API void CachingHostAllocator_resetAccumulatedStats() {
    return at::getHostAllocator(at::kPrivateUse1)->reset_accumulated_stats();
}

C10_DEPRECATED_MESSAGE(
    "CachingHostAllocator_resetPeakStats is deprecated. Please use at::getHostAllocator(at::kPrivateUse1)->reset_peak_stats() instead.")
inline TORCH_CUDA_CPP_API void CachingHostAllocator_resetPeakStats() {
    return at::getHostAllocator(at::kPrivateUse1)->reset_peak_stats();
}


} // namespace at_npu::native
