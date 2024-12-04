#pragma once
#ifndef PYTORCH_DYNOLOGNPUMONITOR_H
#define PYTORCH_DYNOLOGNPUMONITOR_H
#include "MonitorBase.h"
#include "singleton.h"
namespace torch_npu{
namespace profiler{
namespace dyno{
class DynoLogNpuMonitor : public MonitorBase,
                          public Singleton<DynoLogNpuMonitor>{
    friend class Singleton<DynoLogNpuMonitor>;

public:
    DynoLogNpuMonitor() = default;
    void Init() override;
    DataModel Poll() override;

private:
    bool isInitialized = false;
};
}
}
}




#endif //PYTORCH_DYNOLOGNPUMONITOR_H
