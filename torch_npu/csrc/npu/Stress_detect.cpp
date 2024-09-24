#include "stress_detect.h"
#include "torch_npu/csrc/core/npu/NPUException.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"

std::unordered_map<int, std::chrono::time_point<std::chrono::steady_clock>> StressDetector::last_call_times;
std::atomic<bool> StressDetector::task_in_progress(false);
std::atomic<bool> StressDetector::stop_thread(false);
std::atomic<bool> StressDetector::new_task_submitted(false);
std::atomic<bool> StressDetector::thread_initialized(false);
std::promise<int> StressDetector::promise;
std::future<int> StressDetector::current_task_future;
std::thread StressDetector::stress_detect_thread;
std::condition_variable StressDetector::cv;
std::mutex StressDetector::mtx;

int StressDetector::device_id;
void* StressDetector::workspaceAddr = nullptr;
size_t StressDetector::workspaceSize = 0;
const int StressDetector::interval_time = 3600;

// 常驻工作线程的实现
void StressDetector::worker_thread() {
    while (!stop_thread.load()) {
        std::unique_lock<std::mutex> lock(mtx);

        // 等待新任务的提交或线程停止信号
        cv.wait(lock, [] { return new_task_submitted.load() || stop_thread.load(); });

        if (stop_thread.load()) {
            return; // 退出线程
        }

        // 执行任务
        int ret = c10_npu::acl::AclStressDetect(device_id, workspaceAddr, workspaceSize);

        // 任务完成，释放内存
        aclrtFree(workspaceAddr);

        // 设置任务结果并重置标志
        task_in_progress.store(false);
        promise.set_value(ret);  // 传递任务执行结果

        // 重置任务标志
        new_task_submitted.store(false);
    }
}

// 同步执行压力检测任务
int StressDetector::perform_stress_detect(int device_id) {
    auto current_time = std::chrono::steady_clock::now();

    // 检查调用间隔
    if (last_call_times.find(device_id) != last_call_times.end() &&
        std::chrono::duration_cast<std::chrono::seconds>(current_time - last_call_times[device_id]).count() < interval_time) {
        ASCEND_LOGW("StressDetect can only be called once every hour for the given device_id:{%d}, Return 1.", device_id);
        return 1;
    }
    last_call_times[device_id] = current_time;

    // 检查是否已有任务正在进行
    if (task_in_progress.load()) {
        ASCEND_LOGW("Another stress detect task is already in progress.");
        return 1;
    }

    // 如果是第一次调用，启动常驻线程
    if (!thread_initialized.load()) {
        std::lock_guard<std::mutex> lock(mtx);  // 确保线程安全
        if (!thread_initialized.load()) {  // 双重检查
            stress_detect_thread = std::thread(worker_thread);
            thread_initialized.store(true);  // 标记线程已启动
        }
    }

    // 设置任务参数
    task_in_progress.store(true);
    
    // 分配工作空间内存
    workspaceAddr = nullptr;
    uint64_t size = 2;
    workspaceSize = size << 10 << 10 << 10;  // 假设内存大小
    if (workspaceSize > 0) {
        auto ret = c10_npu::acl::AclrtMallocAlign32(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
        if (ret != ACL_ERROR_NONE) {
            c10_npu::NPUCachingAllocator::emptyCache();
            ret = c10_npu::acl::AclrtMallocAlign32(&workspaceAddr, workspaceSize, ACL_MEM_MALLOC_HUGE_FIRST);
            if (ret != ACL_ERROR_NONE) {
                ASCEND_LOGW("call AclrtMallocAlign32 failed, ERROR : %d. Skip StressDetect.", ret);
                task_in_progress.store(false); // 任务结束
                return ACL_ERROR_NONE;
            }
        }
    }

    {
        std::lock_guard<std::mutex> lock(mtx);

        // 准备 promise 和 future
        promise = std::promise<int>();
        current_task_future = promise.get_future();

        // 更新任务相关信息
        StressDetector::device_id = device_id;
        StressDetector::workspaceAddr = workspaceAddr;
        StressDetector::workspaceSize = workspaceSize;

        // 标记新任务已提交
        new_task_submitted.store(true);
    }

    // 通知常驻线程开始任务
    cv.notify_one();

    // 同步等待任务完成并获取结果
    int ret = current_task_future.get();

    return ret;
}

// 关闭线程
void StressDetector::stop_worker_thread() {
    {
        std::lock_guard<std::mutex> lock(mtx);
        stop_thread.store(true);
    }
    cv.notify_one(); // 通知线程退出
    if (stress_detect_thread.joinable()) {
        stress_detect_thread.join(); // 等待线程退出
    }
}