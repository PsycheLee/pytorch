#include "DynoLogNpuMonitor.h"
#include <iostream>
namespace torch_npu{
namespace profiler{
namespace dyno{
void DynoLogNpuMonitor::Init() {
    if (isInitialized) {
        std::cout << "Initialzed." << std::endl;
    }
    std::cout << "Initialzing DynologNpuMonitor..." << std::endl;
}
DataModel DynoLogNpuMonitor::Poll() {
    std::cout << "Polling DynologNpuMonitor..." << std::endl;
    DataModel res;
    return res;
}
}
}
}