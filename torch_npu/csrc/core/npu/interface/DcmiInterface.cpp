#include "DcmiInterface.h"

#include "torch_npu/csrc/core/npu/register/FunctionLoader.h"
#include "torch_npu/csrc/core/npu/NPUException.h"

#include "third_party/dcmi/dcmi_interface_api.h"


namespace c10_npu {
namespace dcmi {
#undef LOAD_FUNCTION
#define LOAD_FUNCTION(funcName) \
  REGISTER_FUNCTION(libdcmi, funcName)
#undef GET_FUNC
#define GET_FUNC(funcName)           \
  GET_FUNCTION(libdcmi, funcName)

REGISTER_LIBRARY(libdcmi)
LOAD_FUNCTION(dcmi_get_driver_version)

int DcmiGetDriverVersion(char *driver_ver, unsigned int len)
{
    typedef int(*dcmiGetDriverVersion)(char *, unsigned int);
    static dcmiGetDriverVersion func = nullptr;
    if (func == nullptr) {
        func = (dcmiGetDriverVersion)GET_FUNC(dcmi_get_driver_version);
    }
    TORCH_CHECK(func, "Failed to find function ", "dcmi_get_driver_version", PROF_ERROR(ErrCode::NOT_FOUND));
    return func(driver_ver, len);
}

}
}
