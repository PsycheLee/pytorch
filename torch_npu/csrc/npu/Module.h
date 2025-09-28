#ifndef THNP_NPU_MODULE_INC
#define THNP_NPU_MODULE_INC
#include "torch_npu/csrc/core/npu/NPUMacros.h"

#include <cstdio>
#include <pthread.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <string>
#include <chrono>
#include <thread>

// 打印 Python 栈 + C++ 栈到 stderr。可选 tag 方便定位。
// cpp_max_frames: C++ 回溯最多抓取的帧数
void PrintPythonAndCppStacks(const char* tag = nullptr, int cpp_max_frames = 128);

inline void PrintStacksSerialized(const char* tag = nullptr, int cpp_max_frames = 128) {
    // 给每次打印的头部加线程信息，便于区分是谁打印的
    long tid = syscall(SYS_gettid); // Linux 线程ID
    char tagged[256];
    if (tag && *tag) {
        snprintf(tagged, sizeof(tagged), "[tid=%ld] %s", tid, tag);
    } else {
        snprintf(tagged, sizeof(tagged), "[tid=%ld]", tid);
    }

    // 串行化：锁定 stderr，避免多线程交错
    flockfile(stderr);
    PrintPythonAndCppStacks(tagged, cpp_max_frames);
    funlockfile(stderr);
}

void THNPModule_setDevice(int idx);
TORCH_NPU_API void RegisterNPUDeviceProperties(PyObject *module);
TORCH_NPU_API void BindGetDeviceProperties(PyObject *module);
TORCH_NPU_API void RegisterNPUDeviceMemories(PyObject *module);
TORCH_NPU_API void BindGetDeviceMemories(PyObject *module);
TORCH_NPU_API void RegisterNpuPluggableAllocator(PyObject *module);
TORCH_NPU_API void initCommMethods();
PyObject *THNPModule_getDevice_wrap(PyObject *self);
PyObject *THNPModule_setDevice_wrap(PyObject *self, PyObject *arg);
PyObject *THNPModule_getDeviceName_wrap(PyObject *self, PyObject *arg);
PyObject *THNPModule_getDriverVersion(PyObject *self);
PyObject *THNPModule_isDriverSufficient(PyObject *self);
PyObject *THNPModule_getCurrentBlasHandle_wrap(PyObject *self);

#define CHANGE_UNIT_SIZE 1024.0
#endif
