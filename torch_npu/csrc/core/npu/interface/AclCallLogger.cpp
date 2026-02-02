#include "AclCallLogger.h"
#include "LogFilter.h"
#include <iostream>

namespace c10_npu {
namespace acl {
namespace log {

void logCall(const char* api, const std::string& args) {
    if (!LogFilter::instance().should_log(api)) {
        return;
    }

    std::cout << "[ACL CALL] " << api;
    if (!args.empty()) {
        std::cout << "(" << args << ")";
    }
    std::cout << std::endl;
}

} // namespace log
} // namespace acl
} // namespace c10_npu
