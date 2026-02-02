#include "LogFilter.h"
#include <cstdlib>
#include <sstream>

namespace c10_npu {
namespace acl {
namespace log {

LogFilter& LogFilter::instance() {
    static LogFilter inst;
    return inst;
}

LogFilter::LogFilter() {
    parse_env();
}

void LogFilter::parse_env() {
    const char* env = std::getenv("TORCH_NPU_LOGS_FILTER");
    if (!env) {
        return;
    }

    std::string s(env);
    std::stringstream ss(s);
    std::string item;

    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;

        if (item[0] == '+') {
            has_whitelist_ = true;
            whitelist_.insert(item.substr(1));
        } else if (item[0] == '-') {
            blacklist_.insert(item.substr(1));
        }
    }
}

bool LogFilter::should_log(const std::string& api) const {
    // 黑名单最高优先级
    if (blacklist_.count(api)) {
        return false;
    }

    // 有白名单时，只允许白名单
    if (has_whitelist_) {
        return whitelist_.count(api) > 0;
    }

    // 默认放行
    return true;
}

} // namespace log
} // namespace acl
} // namespace c10_npu
