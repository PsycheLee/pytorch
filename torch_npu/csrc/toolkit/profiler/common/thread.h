#ifndef TORCH_NPU_TOOLKIT_PROFILER_THREAD_INC
#define TORCH_NPU_TOOLKIT_PROFILER_THREAD_INC

#include <signal.h>
#include <sys/prctl.h>
#include <pthread.h>
#include <string>
namespace torch_npu {
namespace toolkit {
namespace profiler {
class Thread {
public:
  Thread()
    : isAlive_(false),
      pid_(0),
      threadName_("NPUProfiler") {};

  ~Thread() {
    if (isAlive_) {
      pthread_kill(pid_, 0);
    }
  }

  void SetThreadName(const std::string &name) {
    if (!name.empty()) {
      threadName_ = name;
    }
  }

  std::string GetThreadName() {
    return threadName_;
  }

  int Start() {
    int ret = pthread_create(&pid_, nullptr, Execute, (void*)this);
    isAlive_ = (ret == 0) ? true : false;
    return ret;
  }

  int Stop() {
    return Join();
  }

  int Join() {
    int ret = pthread_join(pid_, nullptr);
    isAlive_ = (ret == 0) ? false : true;
    return ret;
  }

private:
  static void* Execute(void *args) {
    Thread *thr = (Thread *)args;
    prctl(PR_SET_NAME, (unsigned long)thr->GetThreadName().data());
    thr->Run();
    return nullptr;
  }
  virtual void Run() = 0;

private:
  bool isAlive_;
  pthread_t pid_;
  std::string threadName_;
};
} // profiler
} // toolkit
} // torch_npu
#endif
