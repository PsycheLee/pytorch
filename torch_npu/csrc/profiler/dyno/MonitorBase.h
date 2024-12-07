#pragma once
#ifndef PYTORCH_MONITORBASE_H
#define PYTORCH_MONITORBASE_H
#include <string>
namespace torch_npu{
namespace profiler{
namespace dyno{
class MonitorBase {
public:
    virtual void Init() = 0;
    virtual std::string Poll() = 0;
};
}
}
}



#endif //PYTORCH_MONITORBASE_H
