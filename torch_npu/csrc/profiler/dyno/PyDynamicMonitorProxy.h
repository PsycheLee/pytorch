#pragma once
#ifndef PYTORCH_PYDYNAMICMONITORPROXY_H
#define PYTORCH_PYDYNAMICMONITORPROXY_H
#include "MonitorBase.h"
#include "DynoLogNpuMonitor.h"
namespace torch_npu {
namespace profiler {
class PyDynamicMonitorProxy {
public:
    PyDynamicMonitorProxy() = default;
    bool InitDyno(int npuId)
    {
        try {
            monitor = dyno::DynoLogNpuMonitor::GetInstance();
            monitor->SetNpuId(npuId);
            bool res = monitor->Init();
            return res;
        } catch (const std::exception &e) {
            ASCEND_LOGE("Error when init dyno %s !", e.what());
            return false;
        }
    }

    std::string PollDyno()
    {
        return monitor->Poll();
    };

private:
    dyno::MonitorBase *monitor = nullptr;
};
} // namespace profiler
} // namespace torch_npu
#endif // PYTORCH_PYDYNAMICMONITORPROXY_H
