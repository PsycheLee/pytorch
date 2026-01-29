#pragma once
#include <cstddef>

namespace c10_npu {
namespace acl {
namespace log {

// 判断是否需要打印该 ACL API
bool shouldLog(const char* api_name);

// 打印 ACL API 调用
void logCall(const char* api_name, const char* fmt, ...);

} // namespace log
} // namespace acl
} // namespace c10_npu


#define ACL_CALL(api_name, expr, fmt, ...)           \
  ([&]() {                                          \
    if (c10_npu::acl::log::shouldLog(api_name)) {   \
      c10_npu::acl::log::logCall(                   \
          api_name, fmt, ##__VA_ARGS__);             \
    }                                               \
    return (expr);                                  \
  })()
