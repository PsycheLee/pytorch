#include "torch_npu/csrc/core/npu/NPUException.h"
#include "torch_npu/csrc/framework/interface/MstxInterface.h"
#include "torch_npu/csrc/core/npu/register/FunctionLoader.h"

namespace at_npu {
namespace native {

#undef LOAD_FUNCTION
#define LOAD_FUNCTION(funcName) \
  REGISTER_FUNCTION(libms_tool_ext, funcName)
#undef GET_FUNC
#define GET_FUNC(funcName)              \
  GET_FUNCTION(libms_tool_ext, funcName)


REGISTER_LIBRARY(libms_tool_ext)
LOAD_FUNCTION(mstxMarkA)
LOAD_FUNCTION(mstxRangeStartA)
LOAD_FUNCTION(mstxRangeEnd)

static mstxRangeId g_rangeId;
static std::unordered_map<mstxRangeId, mstxRangeId> g_rangeIdMap;
static std::unordered_map<mstxRangeId, aclrtStream> g_rangeIdWithStreamMap;

void MstxMarkA(const char* message, aclrtStream stream)
{
    using MstxMarkAFunc = void (*)(const char*, aclrtStream);
    static MstxMarkAFunc func = nullptr;
    if (func == nullptr) {
        func = (MstxMarkAFunc)GET_FUNC(mstxMarkA);
        if (func == nullptr) {
            return;
        }
    }
    TORCH_CHECK(func, "Failed to find function ", "mstxMarkA", PROF_ERROR(ErrCode::NOT_FOUND));
    func(message, stream);
}

mstxRangeId MstxRangeStartA(const char* message, aclrtStream stream)
{
    using MstxRangeStartAFunc = mstxRangeId (*)(const char*, aclrtStream);
    static MstxRangeStartAFunc func = nullptr;
    if (func == nullptr) {
        func = (MstxRangeStartAFunc)GET_FUNC(mstxRangeStartA);
        if (func == nullptr) {
            return MSTX_INVALID_ID;
        }
    }
    TORCH_CHECK(func, "Failed to find function ", "mstxRangeStartA", PROF_ERROR(ErrCode::NOT_FOUND));
    mstxRangeId taskId = func(message, stream);
    g_rangeIdWithStreamMap.insert({g_rangeId, stream});
    g_rangeIdMap.insert({g_rangeId, taskId});
    return taskId;
}

void MstxRangeEnd(mstxRangeId id)
{
    using MstxRangeEndFunc = void (*)(mstxRangeId);
    static MstxRangeEndFunc func = nullptr;
    if (func == nullptr) {
        func = (MstxRangeEndFunc)GET_FUNC(mstxRangeEnd);
        if (func == nullptr) {
            return;
        }
    }
    TORCH_CHECK(func, "Failed to find function ", "mstxRangeEnd", PROF_ERROR(ErrCode::NOT_FOUND));
    func(id);
}

void SetRangeId(mstxRangeId id)
{
    g_rangeId = id;
}

bool IsRangeIdVaild(mstxRangeId id)
{
    return g_rangeIdMap.find(id) != g_rangeIdMap.end();
}

mstxRangeId GetMstxTaskId(mstxRangeId id)
{
    if (g_rangeIdMap.find(id) == g_rangeIdMap.end()) {
        return MSTX_INVALID_ID;
    }
    return g_rangeIdMap[id];
}

bool IsRangeIdWithStream(mstxRangeId id)
{
    return g_rangeIdWithStreamMap.find(id) != g_rangeIdWithStreamMap.end();
}
}
}