#include "torch_npu/csrc/core/npu/NPUEventManager.h"
#include "torch_npu/csrc/core/npu/NPUQueue.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/framework/NPUDefine.h"
#include "torch_npu/csrc/framework/utils/NpuUtils.h"
#include "torch_npu/csrc/toolkit/mocker/inc/mocker_defines.h"
#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/core/npu/THNPUCachingHostAllocator.h"

#include "ATen/record_function.h"

#include <dlfcn.h>
#include <queue>
#include <mutex>
#include <utility>

#include "acl/acl_op_compiler.h"
namespace c10_npu {
namespace {
class Task {
public:
  Task(queue::QueueParamType type, aclrtStream stream)
      : type(type), stream(stream) {}
  Task(queue::QueueParamType type, aclrtStream stream,
       std::vector<uint8_t> &&data)
      : Task(type, stream) {
    this->data = data;
  }
  Task(queue::QueueParamType type, aclrtStream stream, void *raw_data,
       size_t size)
      : Task(type, stream) {
    data.resize(size);
    memcpy(data.data(), raw_data, size);
  }
  template <class T> [[nodiscard]] const T *Data() const {
    return reinterpret_cast<const T *>(data.data());
  }
  queue::QueueParamType type;
  aclrtStream stream;
  std::vector<uint8_t> data;
  std::string label;
  queue::EventAllocatorType allocatorType = queue::RESERVED;
};

class TorchQueueTaskHandle {
public:
  explicit TorchQueueTaskHandle(aclrtStream stream) : stream_(stream) {}
  virtual ~TorchQueueTaskHandle() = default;
  int ProcTask(const Task &task) {
    int before, inner, after = 0;
    GetCost(task.type, &before, &inner, &after);
    if (before > 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(before));
    }
    int result = Proc(task, inner);
    if (after > 0) {
      std::this_thread::sleep_for(std::chrono::microseconds(after));
    }
    return result;
  }
  virtual int Proc(const Task &task, int cost) = 0;
  Task PackTask(queue::QueueParamType type, void *data, size_t size) {
    Task task(type, stream_);
    task.label = MakeLabel(type, data, size);
    Pack(task, type, data, size);
    return task;
  }
  static void GetCost(queue::QueueParamType type, int *before, int *inner,
                      int *after);
  static std::string MakeLabel(queue::QueueParamType type, void *data,
                               size_t size) {
    static_cast<void>(size);
    const static std::vector<std::string> kQueueType = {
        "Unknown",   "Execute",          "MemcpyAsync", "RecordEvent",
        "WaitEvent", "LazyDestroyEvent", "ResetEvent"};
    if (type == queue::QueueParamType::COMPILE_AND_EXECUTE) {
      auto param = static_cast<at_npu::native::ExecuteParas *>(data);
      std::stringstream label;
      label << kQueueType[static_cast<int>(type)] << "(" << param->opType
            << ")";
      return label.str();
    }
    if (type == queue::QueueParamType::ASYNC_MEMCPY) {
      auto param = static_cast<c10_npu::queue::CopyParas *>(data);
      std::stringstream label;
      label << kQueueType[static_cast<int>(type)];
      const static std::vector<std::string> kMemcpyKind = {"H2H", "H2D", "D2H",
                                                           "D2D"};
      label << (param->kind >= kMemcpyKind.size() || param->kind < 0
                    ? "Kind" + std::to_string(param->kind)
                    : kMemcpyKind[param->kind]);
      label << "(" << param->dst << ", " << param->src << ")";
      return label.str();
    }
    if (type == queue::QueueParamType::RECORD_EVENT ||
        type == queue::QueueParamType::WAIT_EVENT ||
        type == queue::QueueParamType::LAZY_DESTROY_EVENT ||
        type == queue::QueueParamType::RESET_EVENT) {
      auto param = static_cast<c10_npu::queue::EventParas *>(data);
      std::stringstream label;
      label << kQueueType[static_cast<int>(type)] << "(" << param->event << ")";
      return label.str();
    }
    return kQueueType.front() + std::to_string(type);
  }

protected:
  virtual void Pack(Task &task, queue::QueueParamType type, void *data,
                    size_t size) {}
  aclrtStream stream_;
};

#define TASK_COST_TIME()                                                       \
  do {                                                                         \
    if (cost > 0) {                                                            \
      std::this_thread::sleep_for(std::chrono::microseconds(cost));            \
    }                                                                          \
  } while (false)

class CompileAndExecute : public TorchQueueTaskHandle {
public:
  explicit CompileAndExecute(aclrtStream stream)
      : TorchQueueTaskHandle(stream) {}
  int Proc(const Task &task, int cost) override {
    TASK_COST_TIME();
    return 0;
  }
};

class AsyncMemcpy : public TorchQueueTaskHandle {
public:
  explicit AsyncMemcpy(aclrtStream stream) : TorchQueueTaskHandle(stream) {}
  int Proc(const Task &task, int cost) override {
    TASK_COST_TIME();
    return 0;
  }
};

class Event : public TorchQueueTaskHandle {
public:
  explicit Event(aclrtStream stream) : TorchQueueTaskHandle(stream) {}
  int Proc(const Task &task, int cost) override {
    TASK_COST_TIME();
    auto event = *task.Data<aclrtEvent>();
    switch (task.type) {
    case queue::QueueParamType::RECORD_EVENT: {
      aclrtRecordEvent(event, stream_);
      if (task.allocatorType == c10_npu::queue::HOST_ALLOCATOR_EVENT) {
        THNPUCachingHostAllocator_insertCompleteEvent(event);
      } else if (task.allocatorType == c10_npu::queue::NPU_ALLOCATOR_EVENT) {
        c10_npu::NPUCachingAllocator::NpuAllocatorInsertRecordedEvent(event);
      }
      aclrtSynchronizeStream(stream_);
      break;
    }
    case queue::QueueParamType::WAIT_EVENT: {
      aclrtStreamWaitEvent(stream_, event);
      aclrtSynchronizeStream(stream_);
      break;
    }
    case queue::QueueParamType::LAZY_DESTROY_EVENT: {
      c10_npu::NPUEventManager::GetInstance().LazyDestroy(event);
      break;
    }
    case queue::QueueParamType::RESET_EVENT: {
      aclrtResetEvent(event, stream_);
      aclrtSynchronizeStream(stream_);
      break;
    }
    default:
      break;
    }
    return 0;
  }
  void Pack(Task &task, queue::QueueParamType type, void *data,
            size_t size) override {
    auto param = static_cast<c10_npu::queue::EventParas *>(data);
    task.allocatorType =  param->eventAllocatorType;
    task.data.resize(sizeof(aclrtEvent), 0U);
    memcpy(task.data.data(), &param->event, sizeof(aclrtEvent));
  }
};

class Default : public TorchQueueTaskHandle {
public:
  explicit Default(aclrtStream stream) : TorchQueueTaskHandle(stream) {}
  int Proc(const Task &task, int cost) override {
    TASK_COST_TIME();
    return 0;
  }
};

class Stream {
public:
  explicit Stream(aclrtStream stream) : stream_(stream) {
    auto event_handle = std::make_shared<Event>(stream);
    handles_ = {
        std::make_shared<Default>(stream),           // OTHERS
        std::make_shared<CompileAndExecute>(stream), // COMPILE_AND_EXECUTE
        std::make_shared<AsyncMemcpy>(stream),       // ASYNC_MEMCPY
        event_handle,                                // RECORD_EVENT
        event_handle,                                // WAIT_EVENT
        event_handle,                                // LAZY_DESTROY_EVENT
        event_handle,                                // RESET_EVENT
    };

    int32_t device = 0;
    aclrtGetDevice(&device);
    worker_ = std::thread([this, device]() {
      aclrtSetDevice(device);
      while (true) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (tasks_.empty() && !cancel_) {
          cond_.wait(lock);
        }
        if (cancel_) {
          while (!tasks_.empty()) {
            auto task = tasks_.front();
            tasks_.pop();
            Proc(task);
            pendingTaskNum_--;
          }
          return;
        }
        auto task = tasks_.front();
        tasks_.pop();
        lock.unlock();
        Proc(task);
        pendingTaskNum_--;
      }
    });
  }

  ~Stream() {
    {
      std::unique_lock<std::mutex> lock(mutex_);
      cancel_ = true;
      cond_.notify_one();
    }
    worker_.join();
  }

  std::shared_ptr<TorchQueueTaskHandle> GetHandle(queue::QueueParamType type) {
    if (type > queue::QueueParamType::RESET_EVENT ||
        type < queue::QueueParamType::COMPILE_AND_EXECUTE) {
      return handles_.front();
    }
    return handles_[type];
  }

  int Launch(queue::QueueParamType type, void *data, size_t size) {
    std::unique_lock<std::mutex> sharedLock(launch_mutex_);
    auto task = GetHandle(type)->PackTask(type, data, size);
    M_DLOG() << "Stream " << stream_ << " launch " << task.label;
    RECORD_FUNCTION("Launch@" + task.label, std::vector<c10::IValue>{});
    std::unique_lock<std::mutex> lock(mutex_);
    if (cancel_) {
      M_DLOG() << "Stream " << stream_ << " skip launch " << task.label
               << " as canceled";
      return 0;
    }
    tasks_.emplace(std::move(task));
    pendingTaskNum_++;
    cond_.notify_one();
    return 0;
  }

  void Sync() {
    std::unique_lock<std::mutex> sharedLock(launch_mutex_);
    while (pendingTaskNum_ > 0 && !cancel_) {
    }
  }

  aclError LaunchSync(const std::string &func, const std::string &msg = "") {
    RECORD_FUNCTION("CpuSyncExe@" + func, std::vector<c10::IValue>{});
    Sync();
    M_DLOG() << "Stream " << stream_ << " proc sync op " << func
             << ", extra:" << msg;
    return ACL_ERROR_NONE;
  }

  void Proc(const Task &task) {
    M_DLOG() << "Stream " << stream_ << " proc " << task.label;
    RECORD_FUNCTION("StreamExe@" + task.label, std::vector<c10::IValue>{});
    (void)GetHandle(task.type)->ProcTask(task);
  }

private:
  aclrtStream stream_;
  std::vector<std::shared_ptr<TorchQueueTaskHandle>> handles_;

  std::thread worker_;
  std::queue<Task> tasks_;
  std::atomic_bool cancel_{};
  std::atomic_int64_t pendingTaskNum_{0};

  std::mutex mutex_;
  std::condition_variable cond_;

  std::mutex launch_mutex_;
};

class StreamManager {
public:
  static StreamManager &Instance() {
    static StreamManager manager;
    return manager;
  }
  int Schedule(queue::QueueParas *task) {
    Stream *stream = GetOrCreate(task->paramStream);
    queue::QueueParamType type = task->paramType;
    void *data = task->paramVal;
    size_t size = task->paramLen;
    auto ret = stream->Launch(type, data, size);
    if (type == queue::QueueParamType::RECORD_EVENT) {
      stream->Sync();
    }
    return ret;
  }

  int ScheduleSync(aclrtStream rtStream, const std::string &func,
                   const std::string &msg = "") {
    Stream *stream = GetOrCreate(rtStream);
    return stream->LaunchSync(func, msg);
  }

private:
  Stream *GetOrCreate(aclrtStream stream) {
    std::unique_lock<std::mutex> lock(mutex_);
    auto it = streams_.find(stream);
    if (it != streams_.end()) {
      return it->second.get();
    }
    streams_[stream] = std::make_unique<Stream>(stream);
    return streams_[stream].get();
  }
  std::mutex mutex_;
  std::map<aclrtStream, std::unique_ptr<Stream>> streams_;
};

namespace stubs {
aclError aclopCompileAndExecuteV2(
    const char *opType, int numInputs, aclTensorDesc *inputDesc[],
    aclDataBuffer *inputs[], int numOutputs, aclTensorDesc *outputDesc[],
    aclDataBuffer *outputs[], aclopAttr *attr, aclopEngineType engineType,
    aclopCompileType compileFlag, const char *opPath, aclrtStream stream) {
  return StreamManager::Instance().ScheduleSync(
      stream, "aclopCompileAndExecuteV2", opType);
}

aclError aclrtSynchronizeStream(aclrtStream stream) {
  return StreamManager::Instance().ScheduleSync(stream,
                                                "aclrtSynchronizeStream");
}
aclError aclrtSynchronizeStreamWithTimeout(aclrtStream stream,
                                           int32_t timeout) {
  return StreamManager::Instance().ScheduleSync(
      stream, "aclrtSynchronizeStreamWithTimeout",
      "timeout:" + std::to_string(timeout));
}

#define MOCK_FUNC(v)                                                           \
  { #v, reinterpret_cast<void *>(v) }

std::map<std::string, void *> stubFuncs = {
    MOCK_FUNC(aclopCompileAndExecuteV2), MOCK_FUNC(aclrtSynchronizeStream),
    MOCK_FUNC(aclrtSynchronizeStreamWithTimeout)};
} // namespace stubs

class MockerLoader {
public:
  static MockerLoader &Instance() {
    static MockerLoader loader("libnpu_mocker.so");
    return loader;
  }

  ~MockerLoader() {
    if (handle_ != nullptr) {
      dlclose(handle_);
    }
  }

  void *Get(const std::string &soName, const std::string &funcName) {
    auto iter = stubs::stubFuncs.find(funcName);
    if (iter != stubs::stubFuncs.end()) {
      return iter->second;
    }
    if (handle_ == nullptr) {
      return nullptr;
    }
    static_cast<void>(soName);
    void *func = dlsym(handle_, funcName.c_str());
    return func;
  }

private:
  explicit MockerLoader(std::string mocker) : mocker_(std::move(mocker)) {
    if (mocker_.empty()) {
      return;
    }
    handle_ = dlopen(mocker_.c_str(), RTLD_LAZY);
    if (handle_ == nullptr) {
      M_DLOG() << "Dlopen " << mocker_ << " failed: " << dlerror();
    }
  }
  std::string mocker_;
  void *handle_ = nullptr;
};

typedef int (*GetMockerCost)(int type, int *before, int *inner, int *after);
void TorchQueueTaskHandle::GetCost(queue::QueueParamType type, int *before,
                                   int *inner, int *after) {
  static GetMockerCost handle = reinterpret_cast<GetMockerCost>(
      MockerLoader::Instance().Get("libnpu_mocker.so", "GetMockerCost"));
  if (handle == nullptr) {
    return;
  }
  handle(static_cast<int>(type), before, inner, after);
}
} // namespace

namespace mocker {
bool Enabled() {
  static bool kIsMocking = IsEnvEnabled("TORCH_NPU_FAKE_MODE");
  return kIsMocking;
}

int Launch(void *raw_data) {
  return StreamManager::Instance().Schedule(
      static_cast<queue::QueueParas *>(raw_data));
}

void *Get(const std::string &soName, const std::string &funcName) {
  return MockerLoader::Instance().Get(soName, funcName);
}
} // namespace mocker
} // namespace c10_npu
