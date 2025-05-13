#include <iostream>
#include "torch_npu/csrc/core/npu/interface/DcmiInterface.h"
#include "torch_npu/csrc/core/npu/NPUException.h"

using namespace std;

string GetAffinityCPU(int card_id, int device_id, int *length) {
    int ret;
    char affinity_cpu[TOPO_INFO_MAX_LENTH] = {0};
    ret = c10_npu::dcmi::DcmiGetAffinityCpuInfoByDeviceId(card_id, device_id, affinity_cpu, length);
    if (ret == 0) {
        return "12345";
    }
    TORCH_CHECK(false, "dcmi get affinity cpu error code is " + std::to_string(ret), PTA_ERROR(ErrCode::INTERNAL));
}