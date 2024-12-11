#include "torch_npu/csrc/core/npu/interface/HcclInterface.h"
#include "torch_npu/csrc/core/npu/NPUException.h"
#include "torch_npu/csrc/core/npu/register/FunctionLoader.h"

namespace at_npu {
namespace hccl {
#undef LOAD_FUNCTION
#define LOAD_FUNCTION(funcName) \
  REGISTER_FUNCTION(libhccl, funcName)
#undef GET_FUNC
#define GET_FUNC(funcName) \
  GET_FUNCTION(libhccl, funcName)

REGISTER_LIBRARY(libhccl)
LOAD_FUNCTION(HcclGetCommName)
LOAD_FUNCTION(HcclCommResume)
LOAD_FUNCTION(HcclCommReserveIpcMemory)
LOAD_FUNCTION(HcclCommReleaseIpcMemory)
LOAD_FUNCTION(HcclValidIpcMemory)
LOAD_FUNCTION(HcclInvalidIpcMemory)

extern HcclResult HcclGetCommNameFace(HcclComm commHandle, char* commName) {
    typedef HcclResult (*HcclGetCommNameFace)(HcclComm commHandle, char* commName);
    static HcclGetCommNameFace func = nullptr;
    if (func == nullptr)
    {
        func = (HcclGetCommNameFace)GET_FUNC(HcclGetCommName);
    }
    TORCH_CHECK(func, "Failed to find function HcclGetCommName,"
                " maybe you cann version is too low, please upgrade it", DIST_ERROR(ErrCode::NOT_FOUND));
    return func(commHandle, commName);
}

extern HcclResult HcclCommResumeFace(HcclComm comm)
{
    typedef HcclResult (*HcclCommResumeFace)(HcclComm comm);
    static HcclCommResumeFace func = nullptr;
    if (func == nullptr) {
        func = (HcclCommResumeFace)GET_FUNC(HcclCommResume);
    }
    TORCH_CHECK(func, "Failed to find function HcclCommResume,"
                " maybe you cann version is too low, please upgrade it", DIST_ERROR(ErrCode::NOT_FOUND));
    return func(comm);
}

extern bool isHcclFeatureSupported(HcclCommConfigCapability configParameter)
{
    typedef uint32_t(*HcclGetCommConfigCapabilityFunc)();
    static HcclGetCommConfigCapabilityFunc func = (HcclGetCommConfigCapabilityFunc) GET_FUNC(
            HcclGetCommConfigCapability);
    if (func == nullptr) {
        return false;
    }
    return configParameter < func();
}

HcclResult HcclCommReserveIpcMemoryFace(HcclComm comm, void *virPtr, size_t size, size_t alignment, void *expectPtr,
                                        uint64_t flags)
{
    ASCEND_LOGE("xxx HcclCommReserveIpcMemory comm: %p, virPtr: %p, size: %zu, alignment: %zu, expectPtr: %p, flags %zu", comm, virPtr, size, alignment, expectPtr, flags);
    return HCCL_SUCCESS;
    typedef HcclResult (*HcclCommReserveIpcMemoryFace)(HcclComm comm, void *virPtr, size_t size, size_t alignment,
            void *expectPtr, uint64_t flags);
    static HcclCommReserveIpcMemoryFace func = nullptr;
    if (func == nullptr) {
        func = (HcclCommReserveIpcMemoryFace)GET_FUNC(HcclCommReserveIpcMemory);
    }
    TORCH_CHECK(func, "Failed to find function HcclCommReserveIpcMemory,"
                      " maybe you cann version is too low, please upgrade it", DIST_ERROR(ErrCode::NOT_FOUND));
    return func(comm, virPtr, size, alignment, expectPtr, flags);
}

HcclResult HcclCommReleaseIpcMemoryFace(HcclComm comm, void *virPtr)
{
    ASCEND_LOGE("xxx HcclCommReleaseIpcMemory comm: %p, virPtr: %p", comm, virPtr);
    return HCCL_SUCCESS;
    typedef HcclResult (*HcclCommReleaseIpcMemoryFace)(HcclComm comm, void *virPtr);
    static HcclCommReleaseIpcMemoryFace func = nullptr;
    if (func == nullptr) {
        func = (HcclCommReleaseIpcMemoryFace)GET_FUNC(HcclCommReleaseIpcMemory);
    }
    TORCH_CHECK(func, "Failed to find function HcclCommReleaseIpcMemory,"
                      " maybe you cann version is too low, please upgrade it", DIST_ERROR(ErrCode::NOT_FOUND));
    return func(comm, virPtr);
}

HcclResult HcclValidIpcMemoryFace(HcclComm comm, void *virPtr, size_t size, size_t offset, aclrtDrvMemHandle handle,
                                  uint64_t flags)
{
    ASCEND_LOGE("xxx HcclValidIpcMemory comm: %p, virPtr: %p, size: %zu, offset: %zu, handle: %p, flags %zu", comm, virPtr, size, offset, handle, flags);
    return HCCL_SUCCESS;
    typedef HcclResult (*HcclValidIpcMemoryFace)(HcclComm comm, void *virPtr, size_t size, size_t offset,
            aclrtDrvMemHandle handle, uint64_t flags);
    static HcclValidIpcMemoryFace func = nullptr;
    if (func == nullptr) {
        func = (HcclValidIpcMemoryFace)GET_FUNC(HcclValidIpcMemory);
    }
    TORCH_CHECK(func, "Failed to find function HcclValidIpcMemory,"
                      " maybe you cann version is too low, please upgrade it", DIST_ERROR(ErrCode::NOT_FOUND));
    return func(comm, virPtr, size, offset, handle, flags);
}

HcclResult HcclInvalidIpcMemoryFace(HcclComm comm, void *virPtr)
{
    ASCEND_LOGE("xxx HcclInvalidIpcMemory comm: %p, virPtr: %p", comm, virPtr);
    return HCCL_SUCCESS;
    typedef HcclResult (*HcclInvalidIpcMemoryFace)(HcclComm comm, void *virPtr);
    static HcclInvalidIpcMemoryFace func = nullptr;
    if (func == nullptr) {
        func = (HcclInvalidIpcMemoryFace)GET_FUNC(HcclInvalidIpcMemory);
    }
    TORCH_CHECK(func, "Failed to find function HcclInvalidIpcMemory,"
                      " maybe you cann version is too low, please upgrade it", DIST_ERROR(ErrCode::NOT_FOUND));
    return func(comm, virPtr);
}
} // namespace native
} // namespace at_npu
