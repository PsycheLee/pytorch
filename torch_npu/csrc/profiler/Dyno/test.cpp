//
// Created by liyou on 2024/12/4.
//
#include "IpcClient.h"
#include <iostream>

using namespace std;
using namespace torch_npu::profiler::dyno;

int main(){
    IpcClient ipcClient;
    ipcClient.registerInstance(0);
    std::cout << "test ipc" << std::endl;
    for (;;) {
        sleep(10);
        std::string res = ipcClient.ipcClientNpuConfig();
        if (res.empty()) {
            std::cout << "Receive form dyno is Empty !" << std::endl;
            continue;
        }
        std::cout << "Receive from dyno is: " << res << std::endl;

    }

    return 0;
};

