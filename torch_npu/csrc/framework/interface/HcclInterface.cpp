#include "torch_npu/csrc/framework/interface/HcclInterface.h"
#include "torch_npu/csrc/core/npu/NPUException.h"
#include "torch_npu/csrc/core/npu/register/FunctionLoader.h"

namespace at_npu {
namespace native {
namespace hccl {
#undef TORCH_NPU_LOAD_FUNCTION
#define TORCH_NPU_LOAD_FUNCTION(funcName) \
  REGISTER_FUNCTION(libhccl, funcName)
#undef LOAD_FUNCTION
#define LOAD_FUNCTION(funcName) \
    _Pragma("GCC warning \"'LOAD_FUNCTION' is deprecated, use 'TORCH_NPU_LOAD_FUNCTION' instead\"") \
    TORCH_NPU_LOAD_FUNCTION(funcName)

#undef TORCH_NPU_GET_FUNC
#define TORCH_NPU_GET_FUNC(funcName) \
  GET_FUNCTION(libhccl, funcName)
#undef GET_FUNC
#define GET_FUNC(funcName) \
    _Pragma("GCC warning \"'GET_FUNC' is deprecated, use 'TORCH_NPU_GET_FUNC' instead\"") \
    TORCH_NPU_GET_FUNC(funcName)

REGISTER_LIBRARY(libhccl)
TORCH_NPU_LOAD_FUNCTION(HcclSetConfig)


extern HcclResult HcclSetConfig(HcclConfig config, HcclConfigValue configValue) {
    typedef HcclResult (*HcclSetConfigFunc)(HcclConfig config, HcclConfigValue configValue);
    static HcclSetConfigFunc func = nullptr;
    if (func == nullptr)
    {
        func = (HcclSetConfigFunc)TORCH_NPU_GET_FUNC(HcclSetConfig);
    }
    if (func == nullptr) {
        TORCH_NPU_WARN(
            "Failed to find this HcclSetConfig function, get real hccl config, need to upgrade hccl version!");
        return HcclResult::HCCL_SUCCESS;
    }
    return func(config, configValue);
}
} // namespace hccl
} // namespace native
} // namespace at_npu