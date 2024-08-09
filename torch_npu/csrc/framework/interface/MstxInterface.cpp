#include "torch_npu/csrc/core/npu/NPUException.h"
#include "torch_npu/csrc/framework/interface/MstxInterface.h"
#include "torch_npu/csrc/core/npu/register/FunctionLoader.h"
#include "torch_npu/csrc/core/npu/npu_log.h"

namespace at_npu {
namespace native {

#undef LOAD_FUNCTION
#define LOAD_FUNCTION(funcName) \
  REGISTER_FUNCTION(libms_tools_ext, funcName)
#undef GET_FUNC
#define GET_FUNC(funcName)              \
  GET_FUNCTION(libms_tools_ext, funcName)


REGISTER_LIBRARY(libms_tools_ext)
LOAD_FUNCTION(mstxRangeStartA)
LOAD_FUNCTION(mstxRangeEnd)

// save python range id to mstx range id.
// when mstx.range_end(id) is called, we can check if this id is invalid
static std::unordered_map<mstxRangeId, mstxRangeId> g_rangeIdMap;

// save python range id to stream.
// when mstx.range_end(id) is called, we cann know if add range end event on pure host or to device aswell.
static std::unordered_map<mstxRangeId, aclrtStream> g_rangeIdWithStreamMap;

mstxRangeId MstxRangeStartA(const char* message, aclrtStream stream, int ptRangeId)
{
    using MstxRangeStartAFunc = mstxRangeId (*)(const char*, aclrtStream);
    static MstxRangeStartAFunc func = nullptr;
    if (func == nullptr) {
        func = (MstxRangeStartAFunc)GET_FUNC(mstxRangeStartA);
        if (func == nullptr) {
            ASCEND_LOGW("Failed to get func mstxRangeStartA");
            return MSTX_INVALID_ID;
        }
    }
    mstxRangeId taskId = func(message, stream);
    g_rangeIdWithStreamMap.insert({ptRangeId, stream});
    g_rangeIdMap.insert({ptRangeId, taskId});
    return taskId;
}

void MstxRangeEnd(int ptRangdId)
{
    using MstxRangeEndFunc = void (*)(mstxRangeId);
    static MstxRangeEndFunc func = nullptr;
    if (func == nullptr) {
        func = (MstxRangeEndFunc)GET_FUNC(mstxRangeEnd);
        if (func == nullptr) {
            ASCEND_LOGW("Failed to get func mstxRangeEnd");
            return;
        }
    }
    if (g_rangeIdMap.find(ptRangdId) == g_rangeIdMap.end()) {
        ASCEND_LOGW("Failed to find mstx range id for python input range id %d", ptRangdId);
        return;
    }
    g_rangeIdMap.erase(ptRangdId);
    func(g_rangeIdMap[ptRangdId]);
}

bool IsRangeIdWithStream(int ptRangeId)
{
    if (g_rangeIdWithStreamMap.find(ptRangeId) == g_rangeIdWithStreamMap.end()) {
        return false;
    }
    g_rangeIdWithStreamMap.erase(ptRangeId);
    return true;
}
}
}