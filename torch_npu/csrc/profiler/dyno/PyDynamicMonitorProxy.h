#pragma once
#ifndef PYTORCH_PYDYNAMICMONITORPROXY_H
#define PYTORCH_PYDYNAMICMONITORPROXY_H
#include "MonitorBase.h"
#include "DynoLogNpuMonitor.h"
namespace torch_npu{
namespace profiler{
class PyDynamicMonitorProxy {
public:
    PyDynamicMonitorProxy() = default;
    void InitDyno() {
        monitor = dyno::DynoLogNpuMonitor::GetInstance();
        monitor->Init();
    };
    std::string pollDyno() {
        return monitor->Poll();
    };

private:
    dyno::MonitorBase* monitor = nullptr;
};
}
}
#endif //PYTORCH_PYDYNAMICMONITORPROXY_H
