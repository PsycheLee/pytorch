#pragma once
#ifndef PYTORCH_DYNOLOGNPUMONITOR_H
#define PYTORCH_DYNOLOGNPUMONITOR_H
#include <torch_npu/csrc/toolkit/profiler/common/singleton.h>
#include "MonitorBase.h"
#include "singleton.h"
namespace torch_npu{
namespace profiler{
namespace dyno{
class DynoLogNpuMonitor : public MonitorBase,
                          public Singleton<DynoLogNpuMonitor>{
    friend class Singleton<DynoLogNpuMonitor>;

public:
    DynoLogNpuMonitor(int32_t npu, unsigned int pollSecTime): npu(npu), pollSecTime(pollSecTime) {};
    void Init() override;
    std::string Poll() override;

private:
    bool isInitialized = false;
    int32_t npu = 0;
    unsigned int pollSecTime = 10;
    IpcClient ipcClient;
};
}
}
}




#endif //PYTORCH_DYNOLOGNPUMONITOR_H
