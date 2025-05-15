#ifndef THNP_GETAFFINITY_INC
#define THNP_GETAFFINITY_INC
#include <string>

std::string GetAffinityCPUInfo(int card_id);
c10_npu::coreIdRange parseAffinityCPU(const std::string cpuString);
void GetExclusiveAffinityCPU();
c10_npu::coreIdRange GetAssignAffinityCPU(int card_id);

#endif