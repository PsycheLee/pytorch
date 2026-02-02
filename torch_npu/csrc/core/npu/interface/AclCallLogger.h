#pragma once
#include <string>

namespace c10_npu {
namespace acl {
namespace log {

void logCall(const char* api, const std::string& args);

} // namespace log
} // namespace acl
} // namespace c10_npu
