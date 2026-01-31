#pragma once
#include <string>
#include <unordered_set>

namespace c10_npu {
namespace acl {
namespace log {

class LogFilter {
public:
    static LogFilter& instance();

    bool should_log(const std::string& api) const;

private:
    LogFilter();

    void parse_env();

    bool has_whitelist_{false};
    std::unordered_set<std::string> whitelist_;
    std::unordered_set<std::string> blacklist_;
};

} // namespace log
} // namespace acl
} // namespace c10_npu
