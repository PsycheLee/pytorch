#include "DynoLogNpuMonitor.h"
#include <iostream>
namespace torch_npu{
namespace profiler{
namespace dyno{
void DynoLogNpuMonitor::Init() {
    if (isInitialized) {
        std::cout << "Initialzed." << std::endl;
    }
    ipcClient.registerInstance(npu);
    isInitialized = true;
    std::cout << "Initialzing DynologNpuMonitor..." << std::endl;
}
std::string DynoLogNpuMonitor::Poll() {
    std::cout << "Polling DynologNpuMonitor..." << std::endl;
    DataModel dataModel;
    sleep(pollSecTime);
    std::string res = ipcClient.ipcClientNpuConfig();
    if (res.empty()) {
        std::cout << "Receive form dyno is Empty !" << std::endl;
        return "";
    }
    std::cout << "Receive from dyno is: " << res << std::endl;
    return res;
}
}
}
}