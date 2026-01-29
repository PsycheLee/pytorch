#include "AclCallLogger.h"

#include <cstdlib>
#include <mutex>
#include <set>
#include <sstream>
#include <string>

#include "torch_npu/csrc/utils/env.h"
#include "torch_npu/csrc/utils/logger.h"

namespace c10_npu {
namespace acl {
namespace log {

namespace {

/**
 * 全局一次性初始化
 */
std::once_flag g_init_flag;
bool g_enabled = false;

/**
 * 运行时白名单（env 可控）
 */
std::set<std::string> g_whitelist;

/**
 * 内置黑名单（框架强约束，不可被 env 覆盖）
 */
const std::set<std::string>& getBuiltinBlacklist()
{
    static const std::set<std::string> blacklist = {
        // 高频 event / query 类接口，禁止打印
        "aclrtQueryEvent",
        "aclrtQueryEventWaitStatus",
        "aclrtQueryEventStatus",
        "aclrtQueryEventRecordedStatus",
        "aclrtSynchronizeEvent",
        "aclrtSynchronizeStream",
        "aclrtEventElapsedTime",

        // 可根据需要继续补充
    };
    return blacklist;
}

/**
 * 解析 env 中的逗号分隔列表
 */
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

/**
 * 初始化（只执行一次）
 */
void initOnce()
{
    // 总开关：TORCH_NPU_LOGS 是否包含 acl
    g_enabled = npu::utils::isEnvEnable("TORCH_NPU_LOGS", "acl");

    // 白名单：运行时可配置
    g_whitelist = parseList(std::getenv("TORCH_NPU_ACL_LOG_WHITELIST"));
}

} // anonymous namespace

/**
 * ACL 日志总开关是否开启
 */
bool isAclLogEnabled()
{
    std::call_once(g_init_flag, initOnce);
    return g_enabled;
}

/**
 * 是否应该打印某个 ACL API
 */
bool shouldLog(const char* api_name)
{
    if (api_name == nullptr) {
        return false;
    }

    std::call_once(g_init_flag, initOnce);

    if (!g_enabled) {
        return false;
    }

    const std::string name(api_name);

    // 1. 内置黑名单：永远不打印
    const auto& blacklist = getBuiltinBlacklist();
    if (blacklist.count(name) > 0) {
        return false;
    }

    // 2. 白名单存在时，仅允许白名单
    if (!g_whitelist.empty() && g_whitelist.count(name) == 0) {
        return false;
    }

    return true;
}

/**
 * 打印 ACL 调用日志
 */
void logCall(const char* api_name, const std::string& args)
{
    // 再次保护（防误用）
    if (!shouldLog(api_name)) {
        return;
    }

    // 统一格式，便于 grep / 解析
    if (!args.empty()) {
        ASCEND_LOGI("[ACL CALL] %s(%s)", api_name, args.c_str());
    } else {
        ASCEND_LOGI("[ACL CALL] %s()", api_name);
    }
}

} // namespace log
} // namespace acl
} // namespace c10_npu
