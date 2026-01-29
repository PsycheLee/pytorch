#pragma once

#include <cstdarg>

namespace c10_npu {
namespace acl {
namespace log {

/**
 * 判断某个 ACL API 是否需要记录日志
 */
bool shouldLog(const char* api_name);

/**
 * 打印 ACL API 调用日志
 * api_name : ACL 接口名
 * fmt      : printf 风格参数描述
 */
void logCall(const char* api_name, const char* fmt, ...);

} // namespace log
} // namespace acl
} // namespace c10_npu


/**
 * ACL 调用统一装饰器
 *
 * 使用方式：
 *   return ACL_CALL("aclrtXXX", func(...), "a=%d, b=%p", a, b);
 */
#define ACL_CALL(api_name, expr, fmt, ...)                         \
  ([&]() {                                                         \
    if (c10_npu::acl::log::shouldLog(api_name)) {                  \
      c10_npu::acl::log::logCall(api_name, fmt, ##__VA_ARGS__);    \
    }                                                              \
    auto _ret = (expr);                                            \
    return _ret;                                                   \
  })()
