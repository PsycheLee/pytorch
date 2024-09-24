#ifndef STRESS_DETECT_H
#define STRESS_DETECT_H

#include <unordered_map>
#include <chrono>
#include <thread>
#include <atomic>
#include <future>
#include <condition_variable>
#include "torch_npu/csrc/core/npu/NPUMacros.h"

class StressDetector {
public:
    TORCH_NPU_API static int perform_stress_detect(int device_id);
    TORCH_NPU_API static void stop_worker_thread();

private:
    static void worker_thread();

    // 记录每个设备上次调用的时间
    static std::unordered_map<int, std::chrono::time_point<std::chrono::steady_clock>> last_call_times;
    
    // 用于检测任务的线程
    static std::thread stress_detect_thread;

    // 控制线程的条件变量和互斥锁
    static std::condition_variable cv;
    static std::mutex mtx;
    
    // 标记任务是否正在进行
    static std::atomic<bool> task_in_progress;
    
    // 标记线程是否应该停止
    static std::atomic<bool> stop_thread;

    // 标记是否有新任务提交
    static std::atomic<bool> new_task_submitted;

    // 任务的promise和future，用于同步等待任务结果
    static std::promise<int> promise;
    static std::future<int> current_task_future;

    // 保存任务相关参数
    static int device_id;
    static void* workspaceAddr;
    static size_t workspaceSize;

    // 任务间隔
    static const int interval_time;

    // 标记线程是否已创建
    static std::atomic<bool> thread_initialized;
};

#endif // STRESS_DETECT_H