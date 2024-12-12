#pragma once
#include <string>
namespace torch_npu {
namespace profiler {
namespace dyno {
class MonitorBase {
public:
    virtual bool Init() = 0;
    virtual std::string Poll() = 0;
    virtual void SetNpuId(int id) = 0;
};
} // namespace dyno
} // namespace profiler
} // namespace torch_npu
