#include "torch_npu/csrc/core/npu/interface/DcmiInterface.h"
#include "torch_npu/csrc/core/npu/register/FunctionLoader.h"
#include "torch_npu/csrc/core/npu/NPUException.h"

namespace c10_npu {
namespace dcmi {

#undef LOAD_FUNCTION
#define LOAD_FUNCTION(funcName) \
    REGISTER_FUNCTION(libdcmi, funcName)
#undef GET_FUNC
#define GET_FUNC(funcName)
    GET_FUNCTION(libdcmi, funcName)

REGISTER_LIBRARY(libdcmi)
LOAD_FUNCTION(dcmi_get_affinity_cpu_info_by_device_id)

int DcmiGetAffinityCpuInfoByDeviceId(int card_id, int device_id, char *affinity_cpu, int *length) {
    using dcmiGetAffinityCpuInfoByDeviceIdFunc = int(*)(int, int, char *, int *);
    static dcmiGetAffinityCpuInfoByDeviceIdFunc func = nullptr;
    if (func == nullptr) {
        func = (dcmiGetAffinityCpuInfoByDeviceIdFunc)GET_FUNC(dcmi_get_affinity_cpu_info_by_device_id);
        if (func == nullptr) {
            TORCH_CHECK(false, "Failed to find function dcmi_get_affinity_cpu_info_by_device_id, "
                " maybe your cann version is too low, please upgrade it");
        }
    }
    return func(card_id, device_id, affinity_cpu, length);

}

}

}