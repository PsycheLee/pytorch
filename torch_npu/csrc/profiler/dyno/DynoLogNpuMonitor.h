#pragma once
#ifndef PYTORCH_DYNOLOGNPUMONITOR_H
#define PYTORCH_DYNOLOGNPUMONITOR_H
#include <torch_npu/csrc/toolkit/profiler/common/singleton.h>
#include "MonitorBase.h"
#include "NpuIpcClient.h"
namespace torch_npu {
namespace profiler {
namespace dyno {
class DynoLogNpuMonitor : public MonitorBase, public torch_npu::toolkit::profiler::Singleton<DynoLogNpuMonitor> {
    friend class torch_npu::toolkit::profiler::Singleton<DynoLogNpuMonitor>;

public:
    DynoLogNpuMonitor() = default;
    bool Init() override;
    std::string Poll() override;
    void SetNpuId(int id) override { npuId = id;}

private:
    bool isInitialized = false;
    int32_t npuId = 0;
    unsigned int pollSecTime = 10;
    IpcClient ipcClient;
};
} // namespace dyno
} // namespace profiler
} // namespace torch_npu
#endif // PYTORCH_DYNOLOGNPUMONITOR_H
