#include "OpInterface.h"
#include "torch_npu/csrc/core/npu/register/FunctionLoader.h"
#include "torch_npu/csrc/core/npu/NPUException.h"

namespace c10_npu {

namespace opapi {
#undef TORCH_NPU_LOAD_FUNCTION
#define TORCH_NPU_LOAD_FUNCTION(funcName) \
  REGISTER_FUNCTION(libopapi, funcName)
#undef LOAD_FUNCTION
#define LOAD_FUNCTION(funcName) \
    _Pragma("GCC warning \"'LOAD_FUNCTION' is deprecated, use 'TORCH_NPU_LOAD_FUNCTION' instead\"") \
    TORCH_NPU_LOAD_FUNCTION(funcName)

#undef TORCH_NPU_GET_FUNC
#define TORCH_NPU_GET_FUNC(funcName)           \
  GET_FUNCTION(libopapi, funcName)
#undef GET_FUNC
#define GET_FUNC(funcName) \
    _Pragma("GCC warning \"'GET_FUNC' is deprecated, use 'TORCH_NPU_GET_FUNC' instead\"") \
    TORCH_NPU_GET_FUNC(funcName)

REGISTER_LIBRARY(libopapi)
TORCH_NPU_LOAD_FUNCTION(aclnnSilentCheck)
TORCH_NPU_LOAD_FUNCTION(aclnnSilentCheckV2)
TORCH_NPU_LOAD_FUNCTION(aclnnReselectStaticKernel)

bool IsExistAclnnSilentCheck()
{
    const static bool isExist = []() -> bool {
        static auto func = TORCH_NPU_GET_FUNC(aclnnSilentCheck);
        return func != nullptr;
    }();
    return isExist;
}

aclnnStatus ReselectStaticKernel()
{
    typedef aclnnStatus (*AclnnApiFunc)();
    static AclnnApiFunc aclnnReselectStaticKernelFunc = nullptr;
    if (aclnnReselectStaticKernelFunc == nullptr) {
        aclnnReselectStaticKernelFunc = (AclnnApiFunc)TORCH_NPU_GET_FUNC(aclnnReselectStaticKernel);
    }
    TORCH_CHECK(aclnnReselectStaticKernelFunc, "Failed to find function ", "aclnnReselectStaticKernel", PTA_ERROR(ErrCode::NOT_FOUND));
    auto ret = aclnnReselectStaticKernelFunc();
    return ret;
}

} // namespace opapi
} // namespace c10_npu
