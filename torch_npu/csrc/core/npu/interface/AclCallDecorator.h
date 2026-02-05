#pragma once

#include <sstream>
#include <exception>
#include <cstdlib>
#include <cstring>
#include "torch_npu/csrc/logging/Logger.h"


static inline bool ShouldLogAclApi(const char* api_name) {

    static const bool filter_disabled = (getenv("TORCH_NPU_LOGS_FILTER") != nullptr);

    if (!filter_disabled) {
        if (strstr(api_name, "Query") != nullptr || strstr(api_name, "Event") != nullptr) {
            return false;
        }
    }
    return true;
}

#define ACL_CALL_LOG(api_name, args_expr)                         \
    do {                                                          \
        if (ShouldLogAclApi(api_name)) {                          \
            try {                                                 \
                std::ostringstream _acl_oss;                      \
                _acl_oss << args_expr;                            \
                npu_logging::logging().getLogger("torch_npu.acl") \
                    ->info("[ACL CALL] %s(%s)", api_name,         \
                          _acl_oss.str().c_str());                \
            } catch (...) {                                       \
            }                                                     \
        }                                                         \
    } while (0)