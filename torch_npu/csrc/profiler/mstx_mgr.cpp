#include <ATen/record_function.h>

#include "torch_npu/csrc/profiler/mstx_mgr.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/NPUFunctions.h"
#include "torch_npu/csrc/framework/interface/MstxInterface.h"
#include "torch_npu/csrc/core/npu/npu_log.h"
#include "torch_npu/csrc/framework/OpCommand.h"

namespace torch_npu {
namespace profiler {
MstxMgr::MstxMgr()
{
}

void MstxMgr::Mark(const std::string &message, const THNPStream* stream)
{
    if (stream == nullptr) {
        at_npu::native::MstxMarkA(message.c_str(), nullptr);
        return;
    }
    aclrtStream mstx_stream = stream->npu_stream.stream(false);
    auto mark_call = [message, mstx_stream]() -> int {
        at_npu::native::MstxMarkA(message.c_str(), mstx_stream);
        return 0;
    };
    RECORD_FUNCTION("mark_op", std::vector<c10::IValue>({}));
    at_npu::native::OpCommand cmd;
    cmd.Name("mstx_mark_op");
    cmd.SetCustomHandler(mark_call);
    cmd.Run();
}

mstxRangeId MstxMgr::RangeStart(const std::string &message, const THNPStream* stream)
{
    mstxRangeId id = rangeId_++;
    if (stream == nullptr) {
        mstxRangeId mstxRangeTaskId = at_npu::native::MstxRangeStartA(message.c_str(), nullptr);
        return id;
    }
    at_npu::native::SetRangeId(id);
    aclrtStream mstx_stream = stream->npu_stream.stream(false);
    auto range_start_call = [message, mstx_stream]() -> int {
        return at_npu::native::MstxRangeStartA(message.c_str(), mstx_stream);
    };
    RECORD_FUNCTION("range_start_op", std::vector<c10::IValue>({}));
    at_npu::native::OpCommand cmd;
    cmd.Name("mstx_range_start_op");
    cmd.SetCustomHandler(range_start_call);
    cmd.Run();
    return id;
}

void MstxMgr::RangeEnd(mstxRangeId rangeId)
{
    if (!at_npu::native::IsRangeIdVaild(rangeId)) {
        ASCEND_LOGE("Param rangeId for range_end is invalid.");
        return;
    }
    mstxRangeId id = at_npu::native::GetMstxTaskId(rangeId);
    if (!at_npu::native::IsRangeIdWithStream(id)) {
        at_npu::native::MstxRangeEnd(id);
    }
    auto range_end_call = [id]() -> int {
        at_npu::native::MstxRangeEnd(id);
        return 0;
    };
    RECORD_FUNCTION("range_end_op", std::vector<c10::IValue>({}));
    at_npu::native::OpCommand cmd;
    cmd.Name("mstx_range_end_op");
    cmd.SetCustomHandler(range_end_call);
    cmd.Run();
}
}
}