#include "DynoLogNpuMonitor.h"
#include <iostream>
#include "utils.h"
namespace torch_npu {
namespace profiler {
namespace dyno {
bool DynoLogNpuMonitor::Init()
{
    if (isInitialized) {
        ASCEND_LOGW("DynoLog npu monitor is initialized !");
        return true;
    }
    int32_t res = ipcClient.RegisterInstance(npuId);
    if (res < 0) {
        return false;
    }
    isInitialized = true;
    ASCEND_LOGI("DynoLog npu monitor initialized success !");
    return true;
}
std::string DynoLogNpuMonitor::Poll()
{
    std::string res = ipcClient.IpcClientNpuConfig();
    if (res.empty()) {
        ASCEND_LOGI("Request for dynolog server is empty !");
        return "";
    }
    ASCEND_LOGI("Received NPU configuration successfully");
    return res;
}
} // namespace dyno
} // namespace profiler
} // namespace torch_npu