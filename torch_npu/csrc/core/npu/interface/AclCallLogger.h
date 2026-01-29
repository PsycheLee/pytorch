#pragma once

#include <string>

namespace c10_npu {
namespace acl {
namespace log {

bool isAclLogEnabled();

/**
 * 判断某个 ACL 接口是否需要打印
 */
bool shouldLog(const char* api_name);

/**
 * 打印 ACL 调用日志（入口）
 */
void logCall(const char* api_name, const std::string& args);

} // namespace log
} // namespace acl
} // namespace c10_npu
