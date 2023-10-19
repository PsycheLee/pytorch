#include <c10/util/Optional.h>

#include "torch_npu/csrc/framework/interface/HcclInterface.h"
#include "torch_npu/csrc/core/npu/NPUException.h"
#include "torch_npu/csrc/core/npu/register/FunctionLoader.h"

namespace at_npu {
namespace native {
namespace hccl {
#undef LOAD_FUNCTION
#define LOAD_FUNCTION(funcName) \
  REGISTER_FUNCTION(libhccl, funcName)
#undef GET_FUNC
#define GET_FUNC(funcName) \
  GET_FUNCTION(libhccl, funcName)

REGISTER_LIBRARY(libhccl)
LOAD_FUNCTION(HcclSetConfig)


extern HcclResult HcclSetConfig(HcclConfig config, HcclConfigValue configValue) {
    typedef HcclResult (*HcclSetConfig)(HcclConfig config, HcclConfigValue configValue);
    static HcclSetConfig func = nullptr;
    if (func == nullptr)
    {
        func = (HcclSetConfig)GET_FUNC(HcclSetConfig);
    }
    if (func == nullptr) {
        TORCH_WARN("Failed to find this HcclSetConfig function!");
        return HcclResult::HCCL_SUCCESS;
    }
    return func(config, configValue);
}
} // namespace hccl
} // namespace native
} // namespace at_npu