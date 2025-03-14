#ifndef THNP_GETCANNINFO_INC
#define THNP_GETCANNINFO_INC
#include "torch_npu/csrc/core/npu/NPUMacros.h"
#include "third_part/acl/inc/acl/acl.h"

void checkMode(auto it);

TORCH_NPU_API std::string GetCANNVersion(std::string mode="CANN");

/*
support version format: a.b.c, a.b.RCd, a.b.Tg, a.b.RCd.alphaf
formula: ((a+1) * 100000000) + ((b+1) * 1000000) + ((c+1) * 10000) + ((d+1) * 100 + 5000) + ((g+1) * 100) - (100 - f)
*/
bool CurrentVersionNotLess(std::string boundaryVersion, std::string mode="CANN");

#endif