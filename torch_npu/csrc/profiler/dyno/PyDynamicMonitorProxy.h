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
    void InitDyno(int npuId)
    {
        monitor = dyno::DynoLogNpuMonitor::GetInstance();
        monitor->setNpuId(npuId);
        monitor->Init();
    };
    std::string pollDyno()
    {
        return monitor->Poll();
    };

private:
    dyno::MonitorBase *monitor = nullptr;
};
} // namespace profiler
} // namespace torch_npu
#endif // PYTORCH_PYDYNAMICMONITORPROXY_H
