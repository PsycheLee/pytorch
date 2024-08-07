#ifndef __TORCH_NPU_MSTXINTERFACE__
#define __TORCH_NPU_MSTXINTERFACE__

#include <third_party/mstx/ms_tools_ext.h>

namespace at_npu {
namespace native {

void MstxMarkA(const char* message, aclrtStream stream);

mstxRangeId MstxRangeStartA(const char* message, aclrtStream stream);

void MstxRangeEnd(mstxRangeId id);

void SetRangeId(mstxRangeId id);

bool IsRangeIdVaild(mstxRangeId id);

mstxRangeId GetMstxTaskId(mstxRangeId id);

bool IsRangeIdWithStream(mstxRangeId id);
}
}

#endif