#ifndef __TORCH_NPU_MSTXINTERFACE__
#define __TORCH_NPU_MSTXINTERFACE__

#include "acl/acl_base.h"

namespace at_npu {
namespace native {

typedef uint64_t mstxRangeId;

bool IsSupportMstxFunc();

void MstxMarkA(const char* message, aclrtStream stream);

int MstxRangeStartA(const char* message, aclrtStream stream, int ptRangeId);

void MstxRangeEnd(int ptRangeId);
}
}

#endif