#include "torch_npu/csrc/framework/interface/HcclInterface.h"
#include "torch_npu/csrc/core/npu/NPUException.h"
#include "torch_npu/csrc/core/npu/register/FunctionLoader.h"

namespace at_npu {
namespace native {
#undef LOAD_FUNCTION
#define LOAD_FUNCTION(funcName) \
  REGISTER_FUNCTION(libhccl, funcName)
#undef GET_FUNC
#define GET_FUNC(funcName) \
  GET_FUNCTION(libhccl, funcName)

REGISTER_LIBRARY(libhccl)
LOAD_FUNCTION(HcclSetConfig)


extern HcclResult HcclSetConfigFace(HcclConfig config, HcclConfigValue configValue) {
    typedef HcclResult (*HcclSetConfigFace)(HcclConfig config, HcclConfigValue configValue);
    static HcclSetConfigFace func = nullptr;
    if (func == nullptr)
    {
        func = (HcclSetConfigFace)GET_FUNC(HcclSetConfig);
    }
    TORCH_CHECK(func, "Failed to find function ", "HcclSetConfig");
    return func(config, configValue);
}
} // namespace native
} // namespace at_npu