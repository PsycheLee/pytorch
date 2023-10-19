#include <c10/util/Exception.h>

#include "libascend_hal.h"
#include "torch_npu/csrc/core/npu/register/FunctionLoader.h"

namespace torch_npu {
namespace profiler {
#undef LOAD_FUNCTION
#define LOAD_FUNCTION(funcName) \
  REGISTER_FUNCTION(libascend_hal, funcName)
#undef GET_FUNC
#define GET_FUNC(funcName)              \
  GET_FUNCTION(libascend_hal, funcName)

REGISTER_LIBRARY(libascend_hal)
LOAD_FUNCTION(halGetDeviceInfo)
LOAD_FUNCTION(halGetAPIVersion)
#define KHZTOMHZ 1000
#define RES_OK    0

int64_t getFreq() {
  typedef int32_t (*getReqFun)(uint32_t, int32_t, int32_t, int64_t*);
  static getReqFun func = nullptr;
  if(func == nullptr){
      func = (getReqFun)GET_FUNC(halGetDeviceInfo);
  }
  int64_t freq = 1;
  if (func == nullptr) {
    TORCH_WARN("Failed to find function halGetDeviceInfo.");
    return 1;
  }
  int32_t ret = func(0,0,24,&freq);
  if (ret != RES_OK) {
    TORCH_WARN("Failed to find freq.");
    return 1;
  }
  return freq/KHZTOMHZ;
}
int64_t getVer() {
  typedef int32_t (*getReqFun)(int32_t*);
  static getReqFun func = nullptr;
  if(func == nullptr){
      func = (getReqFun)GET_FUNC(halGetAPIVersion);
  }
  int32_t ver = 0;
  if (func == nullptr) {
    TORCH_WARN("Failed to find function halGetAPIVersion.");
    return 0;
  }
  int32_t ret = func(&ver);
  if (ret != RES_OK) {
    TORCH_WARN("Failed to find version.");
    return 0;
  }
  return ver;
}
bool IsSyscntEnable() {
  int32_t supportVersion = 0x071905;
  return getVer() >= supportVersion;
}

} // namespace profiler
} // namespace torch_npu

