#include "AclCallLogger.h"

#include <unordered_set>
#include <string>
#include <cstdlib>
#include <sstream>
#include <mutex>

#include "torch_npu/csrc/logging/LogContext.h"

namespace c10_npu {
namespace acl {
namespace log {

using npu_logging::Logger;

/* =========================
 *  logger（torch_npu logging）
 * ========================= */
static std::shared_ptr<Logger> getLogger()
{
    static std::shared_ptr<Logger> logger =
        npu_logging::logging().getLogger("torch_npu.acl");
    return logger;
}

/* =========================
 *  默认黑名单（高频接口）
 * ========================= */
static const std::unordered_set<std::string>& defaultBlacklist()
{
    static const std::unordered_set<std::string> blacklist = {
        "aclrtQueryEventStatus",
        "aclrtQueryEventWaitStatus",
        "aclrtQueryEvent",
        "aclrtSynchronizeEvent",
        "aclrtEventElapsedTime",
    };
    return blacklist;
}

/* =========================
 *  白名单（环境变量）
 * =========================
 * TORCH_NPU_ACL_LOG_ALLOW=aclrtCreateEventWithFlag,aclrtSetOpWaitTimeout
 */
static const std::unordered_set<std::string>& whitelistFromEnv()
{
    static std::unordered_set<std::string> whitelist;
    static std::once_flag init_flag;

    std::call_once(init_flag, []() {
        const char* env = std::getenv("TORCH_NPU_ACL_LOG_ALLOW");
        if (!env || env[0] == '\0') {
            return;
        }

        std::stringstream ss(env);
        std::string item;
        while (std::getline(ss, item, ',')) {
            if (!item.empty()) {
                whitelist.insert(item);
            }
        }
    });

    return whitelist;
}

/* =========================
 *  是否记录日志
 * ========================= */
bool shouldLog(const char* api_name)
{
    auto logger = getLogger();
    if (!logger || !logger->isEnabledFor(npu_logging::Level::DEBUG)) {
        return false;
    }

    const std::string name(api_name);
    const auto& whitelist = whitelistFromEnv();

    // 如果配置了白名单，只打白名单
    if (!whitelist.empty()) {
        return whitelist.count(name) > 0;
    }

    // 默认：不在黑名单才打印
    return defaultBlacklist().count(name) == 0;
}

/* =========================
 *  打印日志
 * ========================= */
void logCall(const char* api_name, const char* fmt, ...)
{
    auto logger = getLogger();
    if (!logger) {
        return;
    }

    char buf[512] = {0};

    va_list args;
    va_start(args, fmt);
    vsnprintf(buf, sizeof(buf), fmt, args);
    va_end(args);

    logger->debug("[ACL_CALL] {}({})", api_name, buf);
}

} // namespace log
} // namespace acl
} // namespace c10_npu
