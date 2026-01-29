#include "AclCallLogger.h"

#include <cstdlib>
#include <mutex>
#include <set>
#include <sstream>
#include <string>

#include "torch_npu/csrc/logging/LogContext.h"

namespace c10_npu {
namespace acl {
namespace log {

namespace {

std::once_flag g_init_flag;

/**
 * 白名单：运行时可配置
 */
std::set<std::string> g_whitelist;

/**
 * 内置黑名单：框架级，永不允许打印
 */
const std::set<std::string>& getBuiltinBlacklist()
{
    static const std::set<std::string> blacklist = {
        "aclrtQueryEvent",
        "aclrtQueryEventWaitStatus",
        "aclrtQueryEventStatus",
        "aclrtQueryEventRecordedStatus",
        "aclrtSynchronizeEvent",
        "aclrtSynchronizeStream",
        "aclrtEventElapsedTime",
    };
    return blacklist;
}

std::set<std::string> parseList(const char* env)
{
    std::set<std::string> result;
    if (env == nullptr || env[0] == '\0') {
        return result;
    }

    std::stringstream ss(env);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            result.insert(item);
        }
    }
    return result;
}

void initOnce()
{
    g_whitelist = parseList(std::getenv("TORCH_NPU_ACL_LOG_WHITELIST"));
}

} // anonymous namespace

bool shouldLog(const char* api_name)
{
    if (api_name == nullptr) {
        return false;
    }

    std::call_once(g_init_flag, initOnce);

    // 获取 logger
    auto logger = npu_logging::logging().getLogger("torch_npu.acl");
    if (!logger) {
        return false;
    }

    const std::string name(api_name);

    // 黑名单优先
    const auto& blacklist = getBuiltinBlacklist();
    if (blacklist.count(name) > 0) {
        return false;
    }

    // 白名单限制
    if (!g_whitelist.empty() && g_whitelist.count(name) == 0) {
        return false;
    }

    return true;
}

void logCall(const char* api_name, const std::string& args)
{
    if (!shouldLog(api_name)) {
        return;
    }

    // 通过 C++ logging 系统打印
    auto logger = npu_logging::logging().getLogger("torch_npu.acl");
    if (!logger) return;

    if (!args.empty()) {
        logger->info("[ACL CALL] %s(%s)", api_name, args.c_str());
    } else {
        logger->info("[ACL CALL] %s()", api_name);
    }
}

} // namespace log
} // namespace acl
} // namespace c10_npu
