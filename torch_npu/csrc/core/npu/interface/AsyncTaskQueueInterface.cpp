#include "AsyncTaskQueueInterface.h"
#include "torch_npu/csrc/core/npu/NPUEventManager.h"
#include "torch_npu/csrc/core/npu/register/OptionsManager.h"
#include <ATen/record_function.h>
#include "torch_npu/csrc/framework/utils/NpuUtils.h"
#include "torch_npu/csrc/framework/NPUDefine.h"
#include "third_party/acl/inc/acl/acl_rt.h"
namespace c10_npu {
namespace queue {
std::atomic<uint64_t> QueueParas::g_QueuePara_correlation_id{0}
void CopyParas::Copy(CopyParas& other) {
  this->dst = other.dst;
  this->dstLen = other.dstLen;
  this->src = other.src;
  this->srcLen = other.srcLen;
  this->kind = other.kind;
}

void EventParas::Copy(EventParas& other) {
  this->event = other.event;
  this->eventAllocatorType = other.eventAllocatorType;
}

class AsyncCopyTask {
public:
  AsyncCopyTask(
      void* dst,
      size_t dstLen,
      void* src,
      size_t srcLen,
      aclrtMemcpyKind kind);
  ~AsyncCopyTask() = default;
  void LaunchCopyTask();

private:
  CopyParas copyParam_;
};

class EventTask {
public:
  explicit EventTask(
      aclrtEvent event,
      EventAllocatorType allocatorType = RESERVED)
      : eventParam_(event, allocatorType){};
  ~EventTask() = default;
  void LaunchRecordTask(
      c10_npu::NPUStream npuStream);
  void LaunchWaitTask(c10_npu::NPUStream npuStream);
  void LaunchResetTask(c10_npu::NPUStream npuStream);
  void LaunchLazyDestroyTask();

private:
  EventParas eventParam_;
};

AsyncCopyTask::AsyncCopyTask(
    void* dst,
    size_t dstLen,
    void* src,
    size_t srcLen,
    aclrtMemcpyKind kind) {
  copyParam_.dst = dst;
  copyParam_.dstLen = dstLen;
  copyParam_.src = src;
  copyParam_.srcLen = srcLen;
  copyParam_.kind = kind;
}

void AsyncCopyTask::LaunchCopyTask() {
  if (c10_npu::option::OptionsManager::CheckQueueEnable()) {
	RECORD_FUNCTION(CopyParasMap[copyParam_.kind], std::vector<c10::IValue>({}));
#ifndef BUILD_LIBTORCH
	at_npu::native::NpuUtils::ProfReportMarkDataToNpuProfiler(0, CopyParasMap[CopyPara_.kind]);
#endif
    QueueParas params(ASYNC_MEMCPY, sizeof(CopyParas), &copyParam_);
    c10_npu::enCurrentNPUStream(&params);
#ifndef BUILD_LIBTORCH
	at_npu::native::NpuUtils::ProfReportMarkDataToNpuProfiler(1, CopyParasMap[CopyPara_.kind], params.QueuePara_correlation_id);
#endif
  } else {
    c10_npu::NPUStream stream = c10_npu::getCurrentNPUStream();
    NPU_CHECK_ERROR(aclrtMemcpyAsync(
        copyParam_.dst,
        copyParam_.dstLen,
        copyParam_.src,
        copyParam_.srcLen,
        copyParam_.kind,
        stream));
  }
}

aclError LaunchAsyncCopyTask(
    void* dst,
    size_t dstLen,
    void* src,
    size_t srcLen,
    aclrtMemcpyKind kind) {
  AsyncCopyTask copyTask(dst, dstLen, src, srcLen, kind);
  copyTask.LaunchCopyTask();
  return ACL_ERROR_NONE;
}

void EventTask::LaunchRecordTask(
    c10_npu::NPUStream npuStream) {
  if (c10_npu::option::OptionsManager::CheckQueueEnable()) {
	RECORD_FUNCTION(EventParasMap[eventParam_.eventAllocatorType], std::vector<c10::IValue>({}));
#ifndef BUILD_LIBTORCH
	at_npu::native::NpuUtils::ProfReportMarkDataToNpuProfiler(0, EventParasMap[eventParam_.eventAllocatorType]);
#endif
    c10_npu::NPUStream currentStream = c10_npu::getCurrentNPUStream();
    c10_npu::setCurrentNPUStream(npuStream);
    QueueParas params(RECORD_EVENT, sizeof(EventParas), &eventParam_);
    c10_npu::enCurrentNPUStream(&params);
    c10_npu::setCurrentNPUStream(currentStream);
#ifndef BUILD_LIBTORCH
	at_npu::native::NpuUtils::ProfReportMarkDataToNpuProfiler(1, EventParasMap[eventParam_.eventAllocatorType], params.QueuePara_correlation_id);
#endif
  } else {
    NPU_CHECK_ERROR(aclrtRecordEvent(eventParam_.event, npuStream));
    ASCEND_LOGI("aclrtRecordEvent is successfully executed, eventParam_.event=%p.", eventParam_.event);
  }
}

aclError HostAllocatorLaunchRecordEventTask(
    aclrtEvent event,
    c10_npu::NPUStream npuStream) {
  EventTask recordTask(event, HOST_ALLOCATOR_EVENT);
  recordTask.LaunchRecordTask(npuStream);
  return ACL_ERROR_NONE;
}

aclError NpuAllocatorLaunchRecordEventTask(
    aclrtEvent event,
    c10_npu::NPUStream npuStream) {
  EventTask recordTask(event, NPU_ALLOCATOR_EVENT);
  recordTask.LaunchRecordTask(npuStream);
  ASCEND_LOGI("NpuAllocatorLaunchRecordEventTask is successfully executed, event=%p.", event);
  return ACL_ERROR_NONE;
}

aclError LaunchRecordEventTask(aclrtEvent event, c10_npu::NPUStream npuStream) {
  EventTask recordTask(event);
  recordTask.LaunchRecordTask(npuStream);
  return ACL_ERROR_NONE;
}

void EventTask::LaunchWaitTask(c10_npu::NPUStream npuStream) {
  if (c10_npu::option::OptionsManager::CheckQueueEnable()) {
	RECORD_FUNCTION(EventParasMap[eventParam_.eventAllocatorType], std::vector<c10::IValue>({}));
#ifndef BUILD_LIBTORCH
	at_npu::native::NpuUtils::ProfReportMarkDataToNpuProfiler(0, EventParasMap[eventParam_.eventAllocatorType]);
#endif
    c10_npu::NPUStream currentStream = c10_npu::getCurrentNPUStream();
    c10_npu::setCurrentNPUStream(npuStream);
    QueueParas params(WAIT_EVENT, sizeof(EventParas), &eventParam_);
    c10_npu::enCurrentNPUStream(&params);
    c10_npu::setCurrentNPUStream(currentStream);
#ifndef BUILD_LIBTORCH
	at_npu::native::NpuUtils::ProfReportMarkDataToNpuProfiler(1, EventParasMap[eventParam_.eventAllocatorType], params.QueuePara_correlation_id);
#endif
  } else {
    NPU_CHECK_ERROR(aclrtStreamWaitEvent(npuStream, eventParam_.event));
    ASCEND_LOGI("aclrtStreamWaitEvent is successfully executed, eventParam_.event=%p.", eventParam_.event);
  }
}

aclError LaunchWaitEventTask(aclrtEvent event, c10_npu::NPUStream npuStream) {
  EventTask waitTask(event);
  waitTask.LaunchWaitTask(npuStream);
  return ACL_ERROR_NONE;
}

void EventTask::LaunchResetTask(c10_npu::NPUStream npuStream) {
  if (c10_npu::option::OptionsManager::CheckQueueEnable()) {
	RECORD_FUNCTION(EventParasMap[eventParam_.eventAllocatorType], std::vector<c10::IValue>({}));
#ifndef BUILD_LIBTORCH
	at_npu::native::NpuUtils::ProfReportMarkDataToNpuProfiler(0, EventParasMap[eventParam_.eventAllocatorType]);
#endif
    c10_npu::NPUStream currentStream = c10_npu::getCurrentNPUStream();
    c10_npu::setCurrentNPUStream(npuStream);
    QueueParas params(RESET_EVENT, sizeof(EventParas), &eventParam_);
    c10_npu::enCurrentNPUStream(&params);
    c10_npu::setCurrentNPUStream(currentStream);
#ifndef BUILD_LIBTORCH
	at_npu::native::NpuUtils::ProfReportMarkDataToNpuProfiler(1, EventParasMap[eventParam_.eventAllocatorType], params.QueuePara_correlation_id);
#endif
  } else {
    NPU_CHECK_ERROR(aclrtResetEvent(eventParam_.event, npuStream));
    ASCEND_LOGI("aclrtResetEvent is successfully executed, eventParam_.event=%p.", eventParam_.event);
  }
}

aclError LaunchResetEventTask(aclrtEvent event, c10_npu::NPUStream npuStream) {
  EventTask resetTask(event);
  resetTask.LaunchResetTask(npuStream);
  return ACL_ERROR_NONE;
}

void EventTask::LaunchLazyDestroyTask() {
  if (c10_npu::option::OptionsManager::CheckQueueEnable()) {
	RECORD_FUNCTION(EventParasMap[eventParam_.eventAllocatorType], std::vector<c10::IValue>({}));
#ifndef BUILD_LIBTORCH
	at_npu::native::NpuUtils::ProfReportMarkDataToNpuProfiler(0, EventParasMap[eventParam_.eventAllocatorType]);
#endif
    QueueParas params(LAZY_DESTROY_EVENT, sizeof(EventParas), &eventParam_);
    c10_npu::enCurrentNPUStream(&params);
#ifndef BUILD_LIBTORCH
	at_npu::native::NpuUtils::ProfReportMarkDataToNpuProfiler(1, EventParasMap[eventParam_.eventAllocatorType], params.QueuePara_correlation_id);
#endif
  } else {
    NPU_CHECK_ERROR(c10_npu::NPUEventManager::GetInstance().LazyDestroy(
        eventParam_.event));
  }
}

aclError LaunchLazyDestroyEventTask(aclrtEvent event) {
  EventTask lazyDestroyTask(event);
  lazyDestroyTask.LaunchLazyDestroyTask();
  return ACL_ERROR_NONE;
}
} // namespace queue
} // namespace c10