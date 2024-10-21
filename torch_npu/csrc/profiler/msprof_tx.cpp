#include "torch_npu/csrc/profiler/msprof_tx.h"

namespace torch_npu {
namespace profiler {

aclError profMark(const char *message, aclrtStream stream)
{
    aclError markRet = at_npu::native::AclProfilingMarkEx(message, strlen(message), stream);
    if (markRet == ACL_ERROR_PROF_MODULES_UNSUPPORTED) {
        ASCEND_LOGE("Failed to find function aclprofMarkEx");
        TORCH_WARN_ONCE("Profiling mark is unsupported, please upgrade CANN version");
        return MARK_SUCCESS;
    }
    return markRet;
}

void profMarkOnHost(const char* message)
{
    auto stamp = at_npu::native::AclprofCreateStamp();
    if (stamp == nullptr) {
        ASCEND_LOGE("Failed to create stamp");
        return;
    }
    at_npu::native::AclprofSetStampTraceMessage(stamp, message, strlen(message));
    at_npu::native::AclprofMark(stamp);
    at_npu::native::AclprofDestroyStamp(stamp);
}

void Mark(const char *message)
{
    if (!ProfilerMgr::GetInstance()->GetNpuTrace().load()) {
        return;
    }
    if (!ProfilerMgr::GetInstance()->GetMsprofTx().load()) {
        return;
    }
    RECORD_FUNCTION("mark_op", std::vector<c10::IValue>({}));
    c10::DeviceIndex device_id = -1;
    aclrtStream stream = c10_npu::getCurrentNPUStreamNoWait(device_id);
    auto mark_call = [message, stream]() -> int {
        return profMark(message, stream);
    };
    at_npu::native::OpCommand cmd;
    cmd.Name("mstx_mark_op");
    cmd.SetCustomHandler(mark_call);
    cmd.Run();
}

void MarkWithStream(const char* message, aclrtStream stream)
{
    if (!ProfilerMgr::GetInstance()->GetMsprofTx().load()) {
        return;
    }
    auto mark_call = [msg_ptr = std::make_shared<std::string>(message), stream]() -> int {
        profMark(msg_ptr->c_str(), stream);
        return 0;
    };
    at_npu::native::OpCommand cmd;
    cmd.Name("mstx_mark_op");
    cmd.SetCustomHandler(mark_call);
    cmd.Run();
}

void MarkOnHost(const char* message)
{
    if (!ProfilerMgr::GetInstance()->GetMsprofTx().load()) {
        return;
    }

    profMarkOnHost(message);
    return;
}

}
}