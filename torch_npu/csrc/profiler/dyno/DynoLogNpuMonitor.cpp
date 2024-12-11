#include "DynoLogNpuMonitor.h"
#include <iostream>
#include "utils.h"
namespace torch_npu {
namespace profiler {
namespace dyno {
void DynoLogNpuMonitor::Init()
{
    if (isInitialized) {
        ASCEND_LOGW("DynoLog npu monitor is initialized !");
    }
    int32_t res = ipcClient.RegisterInstance(npuId);
    if (res < 0) {
        TerminateByTorchCheck("DynoLog npu monitor initialized failed !");
    }
    isInitialized = true;
    ASCEND_LOGI("DynoLog npu monitor initialized success !");
}
std::string DynoLogNpuMonitor::Poll()
{
    ASCEND_LOGI("DynoLog npu monitor polling...... ");
    std::string res = ipcClient.IpcClientNpuConfig();
    if (res.empty()) {
        ASCEND_LOGW("Request for dynolog server is empty !");
        return "";
    }
    return res;
}
} // namespace dyno
} // namespace profiler
} // namespace torch_npu