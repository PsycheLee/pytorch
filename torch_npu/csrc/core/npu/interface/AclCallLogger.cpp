#include "torch_npu/csrc/core/npu/interface/AclCallLogger.h"
#include "torch_npu/csrc/logging/LogContext.h"

#include <unordered_set>
#include <string>
#include <cstdlib>
#include <mutex>
#include <sstream>
#include <cstdarg>
#include <cstdio>

namespace c10_npu {
namespace acl {
namespace log {

namespace {

// -------------------------
// 默认黑名单（性能敏感）
// -------------------------
const std::unordered_set<std::string> kDefaultBlacklist = {
    "aclrtQueryEventStatus",
    "aclrtQueryEventWaitStatus",
    "aclQueryEventRecordedStatus",
    "aclrtQueryEvent",
    "aclrtEventElapsedTime",
};

// -------------------------
// runtime 配置
// -------------------------
std::unordered_set<std::string> gWhitelist;
std::unordered_set<std::string> gBlacklist;
bool gInitialized = false;
std::mutex gInitMutex;

// -------------------------
// 工具函数
// -------------------------
std::unordered_set<std::string> parseListFromEnv(const char* env_name)
{
    std::unordered_set<std::string> result;
    const char* env = std::getenv(env_name);
    if (!env || env[0] == '\0') {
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

// -------------------------
// 初始化（只做一次）
// -------------------------
void initOnce()
{
    std::lock_guard<std::mutex> guard(gInitMutex);
    if (gInitialized) {
        return;
    }

    gWhitelist = parseListFromEnv("TORCH_NPU_ACL_LOG_WHITELIST");
    gBlacklist = parseListFromEnv("TORCH_NPU_ACL_LOG_BLACKLIST");

    gInitialized = true;
}

} // anonymous namespace

// =========================
// 对外接口
// =========================

bool shouldLog(const char* api_name)
{
    if (api_name == nullptr) {
        return false;
    }

    if (!gInitialized) {
        initOnce();
    }

    const std::string name(api_name);

    // 1白名单优先
    if (!gWhitelist.empty()) {
        return gWhitelist.count(name) > 0;
    }

    // 2️用户黑名单
    if (gBlacklist.count(name)) {
        return false;
    }

    // 3️默认黑名单
    if (kDefaultBlacklist.count(name)) {
        return false;
    }

    return true;
}

void logCall(const char* api_name, const char* fmt, ...)
{
    auto logger = npu_logging::logging().getLogger("torch_npu.acl");
    if (!logger) {
        return;
    }

    char buffer[512];

    va_list args;
    va_start(args, fmt);
    vsnprintf(buffer, sizeof(buffer), fmt, args);
    va_end(args);

    logger->debug("[ACL_CALL] %s(%s)", api_name, buffer);
}

} // namespace log
} // namespace acl
} // namespace c10_npu
