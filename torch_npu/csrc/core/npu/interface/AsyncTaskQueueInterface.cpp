#include "AsyncTaskQueueInterface.h"
#include "torch_npu/csrc/core/npu/NPUEventManager.h"
#include "torch_npu/csrc/core/npu/NPUGuard.h"
#include "torch_npu/csrc/core/npu/register/OptionsManager.h"
#include <ATen/record_function.h>
#include "torch_npu/csrc/framework/utils/NpuUtils.h"
#include "torch_npu/csrc/framework/NPUDefine.h"
#include "third_party/acl/inc/acl/acl_rt.h"
#ifndef BUILD_LIBTORCH
#include "torch_npu/csrc/sanitizer/NPUTrace.h"
#endif
namespace c10_npu {
namespace queue {
std::atomic<uint64_t> QueueParas::g_correlation_id{ 0 };
static std::string batch_copy_paras batch_copy_paras = "acl_memcpy_batch_async";
std::map<int64_t, std::string> CopyParas::COPY_PARAS_MAP{
    { ACL_MEMCPY_HOST_TO_HOST, "acl_memcpy_host_to_host" },
    { ACL_MEMCPY_HOST_TO_DEVICE, "acl_memcpy_host_to_device" },
    { ACL_MEMCPY_DEVICE_TO_HOST, "acl_memcpy_device_to_host" },
    { ACL_MEMCPY_DEVICE_TO_DEVICE, "acl_memcpy_device_to_device" },
};
std::map<int64_t, std::string> EventParas::EVENT_PARAS_MAP{
    { RECORD_EVENT, "record_event" },
    { WAIT_EVENT, "wait_event" },
    { LAZY_DESTROY_EVENT, "destroy_event" },
};
void CopyParas::Copy(CopyParas &other)
{
    this->dst = other.dst;
    this->dstLen = other.dstLen;
    this->src = other.src;
    this->srcLen = other.srcLen;
    this->kind = other.kind;
}

void BatchCopyParas::Copy(BatchCopyParas &other)
{
    this->dsts = other.dsts;
    this->dstLens = other.dstLens;
    this->srcs = other.srcs;
    this->srcLens = other.srcLens;
    this->kind = other.kind;
    this->numBatches = other.numBatches;
    this->attrs = other.attrs;
    this->attrsIdxs = other.attrsIdxs;
    this->numAttrs = other.numAttrs;
    this->failIndex = other.failIndex;
    this->batchCopy = other.batchCopy;
}

void EventParas::Copy(EventParas &other)
{
    this->event = other.event;
    this->eventAllocatorType = other.eventAllocatorType;
}

class AsyncCopyTask {
public:
    AsyncCopyTask(void *dst, size_t dstLen, void *src, size_t srcLen, aclrtMemcpyKind kind);
    ~AsyncCopyTask() = default;
    void LaunchCopyTask();

private:
    CopyParas copyParam_;
};

class AsyncBatchCopyTask {
public:
    AsyncBatchCopyTask(void **dsts, size_t *dstLens, void **srcs, size_t *srcLens,
                       size_t numBatches, aclrtMemcpyBatchAttr *attrs, size_t *attrsIdxs,
                       size_t numAttrs, size_t *failIndex, aclrtMemcpyKind kind,bool batchCopy);
    ~AsyncBatchCopyTask() = default;
    void LaunchCopyTask();
    void LaunchBatchCopyTask();

private:
    BatchCopyParas copyParam_;
};

class EventTask {
public:
    explicit EventTask(aclrtEvent event, EventAllocatorType allocatorType = RESERVED)
        : eventParam_(event, allocatorType){};
    ~EventTask() = default;
    void LaunchRecordTask(c10_npu::NPUStream npuStream);
    void LaunchWaitTask(c10_npu::NPUStream npuStream);
    void LaunchLazyDestroyTask(c10::DeviceIndex device_index);

private:
    EventParas eventParam_;
};

AsyncCopyTask::AsyncCopyTask(void *dst, size_t dstLen, void *src, size_t srcLen, aclrtMemcpyKind kind)
{
    copyParam_.dst = dst;
    copyParam_.dstLen = dstLen;
    copyParam_.src = src;
    copyParam_.srcLen = srcLen;
    copyParam_.kind = kind;
}

AsyncBatchCopyTask::AsyncBatchCopyTask(void **dsts, size_t *dstLens, void **srcs, size_t *srcLens,
                                       size_t numBatches, aclrtMemcpyBatchAttr *attrs, size_t *attrsIdxs,
                                       size_t numAttrs, size_t *failIndex, aclrtMemcpyKind kind, bool batchCopy)
{
    copyParam_.dsts = dsts;
    copyParam_.dstLens = dstLens;
    copyParam_.srcs = srcs;
    copyParam_.srcLens = srcLens;
    copyParam_.numBatches = numBatches;
    copyParam_.attrs = attrs;
    copyParam_.attrsIdxs = attrsIdxs;
    copyParam_.numAttrs = numAttrs;
    copyParam_.failIndex = failIndex;
    copyParam_.batchCopy = batchCopy;
    copyParam_.kind = kind;
}

void AsyncCopyTask::LaunchCopyTask()
{
    RECORD_FUNCTION(CopyParas::COPY_PARAS_MAP[copyParam_.kind], std::vector<c10::IValue>({}));
    auto cur_stream = c10_npu::getCurrentNPUStream();
    if (!cur_stream.isSyncLaunchStream() && c10_npu::option::OptionsManager::GetTaskQueueEnable()) {
#ifndef BUILD_LIBTORCH
        at_npu::native::NpuUtils::ProfReportMarkDataToNpuProfiler(0, CopyParas::COPY_PARAS_MAP[copyParam_.kind]);
#endif
        QueueParas params(ASYNC_MEMCPY, sizeof(CopyParas), &copyParam_);
        c10_npu::enCurrentNPUStream(&params);
#ifndef BUILD_LIBTORCH
        at_npu::native::NpuUtils::ProfReportMarkDataToNpuProfiler(1, CopyParas::COPY_PARAS_MAP[copyParam_.kind],
            params.correlation_id);
#endif
    } else {
        c10_npu::NPUStream stream = c10_npu::getCurrentNPUStream();
        if (c10_npu::acl::AclrtMemcpyAsyncWithConditionExist() && copyParam_.kind == aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST) {
            NPU_CHECK_ERROR(c10_npu::acl::AclrtMemcpyAsyncWithCondition(copyParam_.dst, copyParam_.dstLen, copyParam_.src, copyParam_.srcLen,
                copyParam_.kind, stream));
        } else {
            NPU_CHECK_ERROR(aclrtMemcpyAsync(copyParam_.dst, copyParam_.dstLen, copyParam_.src, copyParam_.srcLen,
                copyParam_.kind, stream));
        }
    }
}



void AsyncBatchCopyTask::LaunchCopyTask()
{
    bool batchCopy = copyParam_.batchCopy;
    if(batchCopy){
        //走批量逻辑
        return LaunchBatchCopyTask();
    }
    RECORD_FUNCTION(CopyParas::COPY_PARAS_MAP[copyParam_.kind], std::vector<c10::IValue>({}));
    auto cur_stream = c10_npu::getCurrentNPUStream();
    if (!cur_stream.isSyncLaunchStream() && c10_npu::option::OptionsManager::GetTaskQueueEnable()) {
#ifndef BUILD_LIBTORCH
        at_npu::native::NpuUtils::ProfReportMarkDataToNpuProfiler(0, CopyParas::COPY_PARAS_MAP[copyParam_.kind]);
#endif
        QueueParas params(ASYNC_MEMCPY, sizeof(CopyParas), &copyParam_);
        c10_npu::enCurrentNPUStream(&params);
#ifndef BUILD_LIBTORCH
        at_npu::native::NpuUtils::ProfReportMarkDataToNpuProfiler(1, CopyParas::COPY_PARAS_MAP[copyParam_.kind],
                                                                  params.correlation_id);
#endif
    } else {
        c10_npu::NPUStream stream = c10_npu::getCurrentNPUStream();
        if (c10_npu::acl::AclrtMemcpyAsyncWithConditionExist() && copyParam_.kind == aclrtMemcpyKind::ACL_MEMCPY_DEVICE_TO_HOST) {
            NPU_CHECK_ERROR(c10_npu::acl::AclrtMemcpyAsyncWithCondition(copyParam_.dst, copyParam_.dstLen, copyParam_.src, copyParam_.srcLen,
                                                                        copyParam_.kind, stream));
        } else {
            NPU_CHECK_ERROR(aclrtMemcpyAsync(copyParam_.dst, copyParam_.dstLen, copyParam_.src, copyParam_.srcLen,
                                             copyParam_.kind, stream));
        }
    }
}

void AsyncBatchCopyTask::LaunchBatchCopyTask()
{
    RECORD_FUNCTION(batch_copy_paras, std::vector<c10::IValue>({}));
    auto cur_stream = c10_npu::getCurrentNPUStream();
    if (!cur_stream.isSyncLaunchStream() && c10_npu::option::OptionsManager::GetTaskQueueEnable()) {
#ifndef BUILD_LIBTORCH
        at_npu::native::NpuUtils::ProfReportMarkDataToNpuProfiler(0, batch_copy_paras);
#endif
        QueueParas params(ASYNC_MEMCPY, sizeof(CopyParas), &copyParam_);
        c10_npu::enCurrentNPUStream(&params);
#ifndef BUILD_LIBTORCH
        at_npu::native::NpuUtils::ProfReportMarkDataToNpuProfiler(1, batch_copy_paras,
                                                                  params.correlation_id);
#endif
    } else {
        //切换成兜底方案
        c10_npu::NPUStream stream = c10_npu::getCurrentNPUStream();
//        NPU_CHECK_ERROR(aclrtMemcpyAsync(copyParam_.dst, copyParam_.dstLen, copyParam_.src, copyParam_.srcLen,
    }
}


aclError LaunchAsyncCopyTask(void *dst, size_t dstLen, void *src, size_t srcLen, aclrtMemcpyKind kind)
{
//    AsyncCopyTask copyTask(dst, dstLen, src, srcLen, kind);
//    copyTask.LaunchCopyTask();
    void *dsts[1];
    void *srcs[1];
    size_t dstLens[1];
    size_t srcLens[1];
    dsts[0] = dst;
    srcs[0] = src;
    dstLens[0] = dstLen;
    srcLens[0] = srcLen;
    return LaunchBatchAsyncCopyTask(dsts, dstLens, srcs, srcLens, 0, nullptr, 0, 0, nullptr, kind, false);
}

aclError LaunchBatchAsyncCopyTask(void **dsts, size_t *dstLens, void **srcs, size_t *srcLens,
                                  size_t numBatches, aclrtMemcpyBatchAttr *attrs, size_t *attrsIdxs,
                                  size_t numAttrs, size_t *failIndex, aclrtMemcpyKind kind, bool batchCopy)
{
    AsyncBatchCopyTask copyTask(dsts, dstLens, srcs, srcLens, numBatches, attrs, attrsIdxs, numAttrs, failIndex, kind,
                                batchCopy);
    copyTask.LaunchCopyTask();
    return ACL_ERROR_NONE;
}

void EventTask::LaunchRecordTask(c10_npu::NPUStream npuStream)
{
    RECORD_FUNCTION(EventParas::EVENT_PARAS_MAP[RECORD_EVENT], std::vector<c10::IValue>({}));
    if (!npuStream.isSyncLaunchStream() && c10_npu::option::OptionsManager::GetTaskQueueEnable()) {
#ifndef BUILD_LIBTORCH
        at_npu::native::NpuUtils::ProfReportMarkDataToNpuProfiler(0, EventParas::EVENT_PARAS_MAP[RECORD_EVENT]);
#endif
        uint64_t prof_correlation_id = 0;
        {
            c10_npu::NPUStreamGuard guard(npuStream);
            QueueParas params(RECORD_EVENT, sizeof(EventParas), &eventParam_);
            c10_npu::NPUEventManager::GetInstance().IncreaseUnrecordedCount(eventParam_.event);
            c10_npu::enCurrentNPUStream(&params);
            prof_correlation_id = params.correlation_id;
        }
        ASCEND_LOGD("Event: LaunchRecordTask is successfully executed, event=%p", eventParam_.event);
#ifndef BUILD_LIBTORCH
        at_npu::native::NpuUtils::ProfReportMarkDataToNpuProfiler(1, EventParas::EVENT_PARAS_MAP[RECORD_EVENT],
            prof_correlation_id);
#endif
    } else {
        NPU_CHECK_ERROR(aclrtRecordEvent(eventParam_.event, npuStream));
        ASCEND_LOGI("Event: aclrtRecordEvent is successfully executed, stream=%p, event=%p", npuStream.stream(false),
            eventParam_.event);
    }
}

aclError LaunchRecordEventTask(aclrtEvent event, c10_npu::NPUStream npuStream)
{
    EventTask recordTask(event);
    recordTask.LaunchRecordTask(npuStream);
#ifndef BUILD_LIBTORCH
    const c10_npu::impl::PyCallbackTrigger *trigger = c10_npu::impl::NPUTrace::getTrace();
    if (C10_UNLIKELY(trigger)) {
        trigger->traceNpuEventRecord(reinterpret_cast<uintptr_t>(event),
            reinterpret_cast<uintptr_t>(npuStream.stream(false)));
    }
#endif
    return ACL_ERROR_NONE;
}

void EventTask::LaunchWaitTask(c10_npu::NPUStream npuStream)
{
    RECORD_FUNCTION(EventParas::EVENT_PARAS_MAP[WAIT_EVENT], std::vector<c10::IValue>({}));
    if (!npuStream.isSyncLaunchStream() && c10_npu::option::OptionsManager::GetTaskQueueEnable()) {
#ifndef BUILD_LIBTORCH
        at_npu::native::NpuUtils::ProfReportMarkDataToNpuProfiler(0, EventParas::EVENT_PARAS_MAP[WAIT_EVENT]);
#endif
        uint64_t prof_correlation_id = 0;
        {
            c10_npu::NPUStreamGuard guard(npuStream);
            QueueParas params(WAIT_EVENT, sizeof(EventParas), &eventParam_);
            c10_npu::enCurrentNPUStream(&params);
            prof_correlation_id = params.correlation_id;
        }
        ASCEND_LOGI("Event: LaunchWaitTask is successfully executed, event=%p", eventParam_.event);
#ifndef BUILD_LIBTORCH
        at_npu::native::NpuUtils::ProfReportMarkDataToNpuProfiler(1, EventParas::EVENT_PARAS_MAP[WAIT_EVENT],
            prof_correlation_id);
#endif
    } else {
        NPU_CHECK_ERROR(aclrtStreamWaitEvent(npuStream, eventParam_.event));
        ASCEND_LOGI("Event: aclrtStreamWaitEvent is successfully executed, stream=%p, event=%p",
            npuStream.stream(false), eventParam_.event);
    }
}

aclError LaunchWaitEventTask(aclrtEvent event, c10_npu::NPUStream npuStream)
{
    EventTask waitTask(event);
    waitTask.LaunchWaitTask(npuStream);
#ifndef BUILD_LIBTORCH
    const c10_npu::impl::PyCallbackTrigger *trigger = c10_npu::impl::NPUTrace::getTrace();
    if (C10_UNLIKELY(trigger)) {
        trigger->traceNpuEventWait(reinterpret_cast<uintptr_t>(event),
            reinterpret_cast<uintptr_t>(npuStream.stream(false)));
    }
#endif
    return ACL_ERROR_NONE;
}

void EventTask::LaunchLazyDestroyTask(c10::DeviceIndex device_index)
{
    RECORD_FUNCTION(EventParas::EVENT_PARAS_MAP[LAZY_DESTROY_EVENT], std::vector<c10::IValue>({}));
    auto cur_stream = c10_npu::getCurrentNPUStream();
    if (!cur_stream.isSyncLaunchStream() && c10_npu::option::OptionsManager::GetTaskQueueEnable()) {
#ifndef BUILD_LIBTORCH
        at_npu::native::NpuUtils::ProfReportMarkDataToNpuProfiler(0, EventParas::EVENT_PARAS_MAP[LAZY_DESTROY_EVENT]);
#endif
        QueueParas params(LAZY_DESTROY_EVENT, sizeof(EventParas), &eventParam_);
        c10_npu::enCurrentNPUStream(&params, device_index);
        ASCEND_LOGD("Event: LaunchLazyDestroyTask is successfully executed, event=%p", eventParam_.event);
#ifndef BUILD_LIBTORCH
        at_npu::native::NpuUtils::ProfReportMarkDataToNpuProfiler(1, EventParas::EVENT_PARAS_MAP[LAZY_DESTROY_EVENT],
            params.correlation_id);
#endif
    } else {
        NPU_CHECK_ERROR(c10_npu::NPUEventManager::GetInstance().LazyDestroy(eventParam_.event), "aclrtDestroyEvent");
    }
}

aclError LaunchLazyDestroyEventTask(aclrtEvent event, c10::DeviceIndex device_index)
{
    EventTask lazyDestroyTask(event);
#ifndef BUILD_LIBTORCH
    const c10_npu::impl::PyCallbackTrigger *trigger = c10_npu::impl::NPUTrace::getTrace();
    if (C10_UNLIKELY(trigger)) {
        trigger->traceNpuEventDeletion(reinterpret_cast<uintptr_t>(event));
    }
#endif
    lazyDestroyTask.LaunchLazyDestroyTask(device_index);
    return ACL_ERROR_NONE;
}
} // namespace queue
} // namespace c10
