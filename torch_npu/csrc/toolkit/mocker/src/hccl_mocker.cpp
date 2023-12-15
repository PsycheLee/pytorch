#include "stdio.h"

#include "hccl/hccl.h"
#include "hccl/hccl_types.h"

#include "mocker_defines.h"

static bool initialized = false;
__attribute__((constructor)) void InitMockHccl() {
  if (initialized) {
    return;
  }
  RECORD_MOCKER_LOADED("hccl");
  initialized = true;
}

__attribute__((destructor)) void DeInitMockHccl() {
  if (!initialized) {
    return;
  }
  RECORD_MOCKER_UNLOADED("hccl");
  initialized = false;
}

#ifdef __cplusplus
extern "C" {
#endif

HcclResult HcclGetRootInfo(HcclRootInfo *rootInfo) {
  RECORD_MOCK();
  return HCCL_SUCCESS;
}

HcclResult HcclCommInitClusterInfo(const char *clusterInfo, uint32_t rank,
                                   HcclComm *comm) {
  RECORD_MOCK();
  return HCCL_SUCCESS;
}

HcclResult HcclCommInitRootInfo(uint32_t nRanks, const HcclRootInfo *rootInfo,
                                uint32_t rank, HcclComm *comm) {
  RECORD_MOCK();
  return HCCL_SUCCESS;
}

#ifdef __cplusplus
}
#endif
