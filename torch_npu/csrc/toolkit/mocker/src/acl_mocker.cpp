#include "dlfcn.h"
#include "stdio.h"
#include "stdlib.h"
#include <cstring>
#include <string>

#include "acl/acl_rt.h"

#include "mocker_defines.h"

static bool initialized = false;

static void *realAclHandle = nullptr;

#define DEF_MOCK_ORIGIN(F, ...)                                                \
  typedef aclError (*F##_t)(__VA_ARGS__);                                      \
  static F##_t real_##F = nullptr

#define LOAD_MOCK_ORIGIN(F) real_##F = (F##_t)dlsym(realAclHandle, #F)
#define CALL_ORIGIN(F, ...) real_##F(__VA_ARGS__)

DEF_MOCK_ORIGIN(aclrtSetDevice, int32_t deviceId);
DEF_MOCK_ORIGIN(aclrtGetDevice, int32_t *deviceId);
DEF_MOCK_ORIGIN(aclrtResetDevice, int32_t deviceId);
DEF_MOCK_ORIGIN(aclrtGetDeviceCount, uint32_t *count);
DEF_MOCK_ORIGIN(aclrtQueryEvent, aclrtEvent event, aclrtEventStatus *status);
DEF_MOCK_ORIGIN(aclrtQueryEventStatus, aclrtEvent event,
                aclrtEventRecordedStatus *status);
DEF_MOCK_ORIGIN(aclrtCreateEvent, aclrtEvent *event);
DEF_MOCK_ORIGIN(aclrtCreateEventWithFlag, aclrtEvent *event, uint32_t flag);
DEF_MOCK_ORIGIN(aclrtResetEvent, aclrtEvent event, aclrtStream stream);
DEF_MOCK_ORIGIN(aclrtDestroyEvent, aclrtEvent event);
DEF_MOCK_ORIGIN(aclrtRecordEvent, aclrtEvent event, aclrtStream stream);
DEF_MOCK_ORIGIN(aclrtStreamWaitEvent, aclrtStream stream, aclrtEvent event);
DEF_MOCK_ORIGIN(aclrtSynchronizeEvent, aclrtEvent event);
DEF_MOCK_ORIGIN(aclrtEventElapsedTime, float *ms, aclrtEvent start,
                aclrtEvent end);
DEF_MOCK_ORIGIN(aclrtMemcpy, void *dst, size_t destMax, const void *src,
                size_t count, aclrtMemcpyKind kind);
DEF_MOCK_ORIGIN(aclrtQueryDeviceStatus, int32_t deviceId, aclrtDeviceStatus *deviceStatus);

__attribute__((constructor)) void InitMockAcl() {
  if (initialized) {
    return;
  }
  realAclHandle = dlopen("libascendcl.so", RTLD_LAZY);
  if (realAclHandle == nullptr) {
    printf("Failed to open libascendcl.so %s\n", dlerror());
    exit(1);
  }
  LOAD_MOCK_ORIGIN(aclrtSetDevice);
  LOAD_MOCK_ORIGIN(aclrtGetDevice);
  LOAD_MOCK_ORIGIN(aclrtResetDevice);
  LOAD_MOCK_ORIGIN(aclrtGetDeviceCount);
  LOAD_MOCK_ORIGIN(aclrtQueryEvent);
  LOAD_MOCK_ORIGIN(aclrtQueryEventStatus);
  LOAD_MOCK_ORIGIN(aclrtCreateEvent);
  LOAD_MOCK_ORIGIN(aclrtCreateEventWithFlag);
  LOAD_MOCK_ORIGIN(aclrtResetEvent);
  LOAD_MOCK_ORIGIN(aclrtDestroyEvent);
  LOAD_MOCK_ORIGIN(aclrtRecordEvent);
  LOAD_MOCK_ORIGIN(aclrtStreamWaitEvent);
  LOAD_MOCK_ORIGIN(aclrtSynchronizeEvent);
  LOAD_MOCK_ORIGIN(aclrtEventElapsedTime);
  LOAD_MOCK_ORIGIN(aclrtMemcpy);
  LOAD_MOCK_ORIGIN(aclrtQueryDeviceStatus);

  initialized = true;
  RECORD_MOCKER_LOADED("acl");
}

__attribute__((destructor)) void DeInitMockAcl() {
  if (!initialized) {
    return;
  }
  if (realAclHandle != nullptr) {
    dlclose(realAclHandle);
  }
  RECORD_MOCKER_UNLOADED("acl");
  initialized = false;
}

thread_local int32_t currentDeviceId = -1;
uint32_t RealDeviceCount() {
  static uint32_t deviceCount = []() {
    if (IsEnvEnabled("TORCH_NPU_FAKE_MODE_FORCE_SINGLE_DEVICE")) {
      M_DLOG() << "Mocker force device count to 1";
      return 1U;
    }
    uint32_t deviceCount = 0;
    CALL_ORIGIN(aclrtGetDeviceCount, &deviceCount);
    M_DLOG() << "Mocker detect real device count " << deviceCount;
    return deviceCount;
  }();
  return deviceCount;
}

#ifdef __cplusplus
extern "C" {
#endif

aclError aclrtMalloc(void **devPtr, size_t size, aclrtMemMallocPolicy policy) {
  RECORD_MOCK();
  *devPtr = malloc(32U);
  M_DLOG() << "Mocking malloc " << size << " bytes to " << *devPtr;
  memset(*devPtr, 0, 32U);
  return ACL_SUCCESS;
}

aclError aclrtMallocAlign32(void **devPtr, size_t size,
                            aclrtMemMallocPolicy policy) {
  RECORD_MOCK();
  *devPtr = malloc(32U);
  M_DLOG() << "Mocking malloc " << size << " bytes to " << *devPtr
           << ", align32";
  memset(*devPtr, 0, 32U);
  return ACL_SUCCESS;
}

aclError aclrtFree(void *devPtr) {
  RECORD_MOCK();
  free(devPtr);
  return ACL_SUCCESS;
}

aclError aclrtMemcpy(void *dst, size_t destMax, const void *src, size_t count,
                     aclrtMemcpyKind kind) {
  RECORD_MOCK();
  if (kind == ACL_MEMCPY_DEVICE_TO_HOST) {
    M_DLOG() << "Mocking copy from device " << src << " to host " << dst
             << " size " << count;
    memset(dst, 0, count);
  }
  return ACL_SUCCESS;
}

aclError aclrtGetDeviceCount(uint32_t *count) {
  RECORD_MOCK();
  *count = 8U;
  return ACL_SUCCESS;
}

aclError aclrtSetDevice(int32_t deviceId) {
  RECORD_MOCK();
  currentDeviceId = deviceId;
  if (deviceId >= RealDeviceCount()) {
    M_DLOG() << "Mocking aclrtSetDevice from device " << deviceId << " to 0";
    return CALL_ORIGIN(aclrtSetDevice, 0);
  }
  return CALL_ORIGIN(aclrtSetDevice, deviceId);
}

aclError aclrtResetDevice(int32_t deviceId) {
  RECORD_MOCK();
  if (deviceId >= RealDeviceCount()) {
    M_DLOG() << "Mocking aclrtResetDevice from device " << deviceId << " to 0";
    return CALL_ORIGIN(aclrtResetDevice, 0);
  }
  return CALL_ORIGIN(aclrtResetDevice, deviceId);
}

aclError aclrtGetDevice(int32_t *deviceId) {
  RECORD_MOCK();
  if (currentDeviceId == -1) {
    return ACL_ERROR_UNINITIALIZE;
  }
  CALL_ORIGIN(aclrtGetDevice, deviceId);
  if (*deviceId != currentDeviceId) {
    M_DLOG() << "Mocking aclrtGetDevice from real " << *deviceId << " to "
             << currentDeviceId;
    *deviceId = currentDeviceId;
  }
  return ACL_SUCCESS;
}

aclError aclrtQueryEvent(aclrtEvent event, aclrtEventStatus *status) {
  return CALL_ORIGIN(aclrtQueryEvent, event, status);
}
aclError aclrtQueryEventStatus(aclrtEvent event,
                               aclrtEventRecordedStatus *status) {
  return CALL_ORIGIN(aclrtQueryEventStatus, event, status);
}
aclError aclrtCreateEvent(aclrtEvent *event) {
  auto ret = CALL_ORIGIN(aclrtCreateEvent, event);
  M_DLOG() << "Create default event " << *event;
  return ret;
}

aclError aclrtCreateEventWithFlag(aclrtEvent *event, uint32_t flag) {
  auto ret = CALL_ORIGIN(aclrtCreateEventWithFlag, event, flag);
  M_DLOG() << "Create event " << *event << " with flag " << flag;
  return ret;
}

aclError aclrtQueryDeviceStatus(int32_t deviceId, aclrtDeviceStatus *deviceStatus) {
  M_DLOG() << "Query device " << deviceId << " status";
  *deviceStatus = ACL_RT_DEVICE_STATUS_NORMAL;
  return ACL_SUCCESS;
}

aclError aclrtResetEvent(aclrtEvent event, aclrtStream stream) {
  return CALL_ORIGIN(aclrtResetEvent, event, stream);
}

aclError aclrtDestroyEvent(aclrtEvent event) {
  return CALL_ORIGIN(aclrtDestroyEvent, event);
}
aclError aclrtRecordEvent(aclrtEvent event, aclrtStream stream) {
  return CALL_ORIGIN(aclrtRecordEvent, event, stream);
}
aclError aclrtStreamWaitEvent(aclrtStream stream, aclrtEvent event) {
  return ACL_SUCCESS;
}
aclError aclrtSynchronizeEvent(aclrtEvent event) {
  return CALL_ORIGIN(aclrtSynchronizeEvent, event);
}
aclError aclrtEventElapsedTime(float *ms, aclrtEvent start, aclrtEvent end) {
  return CALL_ORIGIN(aclrtEventElapsedTime, ms, start, end);
}

#ifdef __cplusplus
}
#endif
