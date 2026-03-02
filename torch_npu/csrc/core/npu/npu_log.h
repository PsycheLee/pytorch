#pragma once

#include <iostream>
#include <string>
#include <stdio.h>
#include "third_party/acl/inc/acl/acl_base.h"
#include "torch_npu/csrc/core/npu/register/OptionsManager.h"

#define NPUStatus std::string
#define NPU_STATUS_SUCCESS "SUCCESS"
#define NPU_STATUS_INTERNAL_ERROR "INTERNAL_ERROR"
#define NPU_STATUS_PARAM_ERROR "PARAM_ERROR"
#define NPU_STATUS_ALLOC_ERROR "ALLOC_ERROR"
#define NPU_STATUS_FAILED "FAILED"

static std::unordered_map<int32_t, std::string> getLogLevelMode()
{
    std::unordered_map<int32_t, std::string> logLevelMode = {{0, "debug"}, {1, "info"}, {2, "warning"}, {3, "error"}, {4, "null"}};
    return logLevelMode;
}

C10_NPU_API inline bool isACLGlobalLogOn(aclLogLevel level)
{
    const static int getACLGlobalLogLevel = []() -> int {
        char* env_val = std::getenv("ASCEND_GLOBAL_LOG_LEVEL");
        int64_t envFlag = (env_val != nullptr) ? strtol(env_val, nullptr, 10) : ACL_ERROR;
        std::unordered_map<int32_t, std::string> logLevelMode = getLogLevelMode();
        if (logLevelMode.find(envFlag) == logLevelMode.end()) {
            throw std::runtime_error("ASCEND_GLOBAL_LOG_LEVEL should be 0, 1, 2, 3 or 4.");
        }
        return static_cast<int>(envFlag);
    }();
    return (getACLGlobalLogLevel <= level);
}

#define ASCEND_LOGE(fmt, ...)                                                                           \
    do {                                                                                                \
        if (isACLGlobalLogOn(ACL_ERROR)) {                                                              \
            aclAppLog(ACL_ERROR, __FILE__, __FUNCTION__, __LINE__, "[PTA]:"#fmt, ##__VA_ARGS__);        \
        }                                                                                               \
    } while (0);
#define ASCEND_LOGW(fmt, ...)                                                                           \
    do {                                                                                                \
        if (isACLGlobalLogOn(ACL_WARNING)) {                                                            \
            aclAppLog(ACL_WARNING, __FILE__, __FUNCTION__, __LINE__, "[PTA]:"#fmt, ##__VA_ARGS__);      \
        }                                                                                               \
    } while (0);
#define ASCEND_LOGI(fmt, ...)                                                                           \
    do {                                                                                                \
        if (isACLGlobalLogOn(ACL_INFO)) {                                                               \
            aclAppLog(ACL_INFO, __FILE__, __FUNCTION__, __LINE__, "[PTA]:"#fmt, ##__VA_ARGS__);         \
        }                                                                                               \
    } while (0);
#define ASCEND_LOGD(fmt, ...)                                                                           \
    do {                                                                                                \
        if (isACLGlobalLogOn(ACL_DEBUG)) {                                                              \
            aclAppLog(ACL_DEBUG, __FILE__, __FUNCTION__, __LINE__, "[PTA]:"#fmt, ##__VA_ARGS__);        \
        }                                                                                               \
    } while (0);
