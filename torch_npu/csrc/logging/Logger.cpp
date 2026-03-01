#include <iostream>
#include <cstdio>
#include <ctime>
#include <unordered_map>
#include <vector>
#include <iomanip>
#include <sys/syscall.h>
#include "third_party/acl/inc/acl/acl_base.h"
#include "torch_npu/csrc/logging/Logger.h"
#include "torch_npu/csrc/logging/LogContext.h"
#include "torch_npu/csrc/core/npu/npu_log.h"
#include "torch_npu/csrc/core/npu/register/OptionsManager.h"

namespace npu_logging {
static const int BASE_PRINT_LIMIT = 1024;
static const int LONG_PRINT_LIMIT = 4096;

void Logger::setAllowLevel(LoggingLevel level)
{
    allow_level_ = level;
}

LoggingLevel Logger::getAllowLevel()
{
    return allow_level_;
}

void Logger::setQName(const std::string& qname)
{
    qname_ = qname;
}

std::string Logger::getQName()
{
    return qname_;
}

void Logger::log(LoggingLevel level, const std::string& levelStr, const int log_buffer_size, const char* format, va_list args)
{
    char buffer[log_buffer_size] = {0};

    int ret = vsnprintf(buffer, log_buffer_size, format, args);
    if (ret < 0) {
        return;
    }
    struct timespec ts = {0};
    clock_gettime(CLOCK_REALTIME, &ts);
    struct tm tm = {0};
    localtime_r(&ts.tv_sec, &tm);

    char timeBuffer[64] = {0};
    std::strftime(timeBuffer, sizeof(timeBuffer), "%Y-%m-%d %H:%M:%S", &tm);

    long nowMs = ts.tv_nsec / 1000000;

    auto rank = c10_npu::option::OptionsManager::GetRankId();
    std::ostringstream oss;
    if (rank != -1) {
        oss << "[rank:" << rank << "]:";
    }
    // Keep 3 decimal places for milliseconds.
    oss << "[" << getpid() << "] [" << timeBuffer << ":" << std::setfill('0') << std::setw(3) << nowMs << "] "
        << name_ << ": [" << levelStr << "] [" << syscall(SYS_gettid) << "] " << buffer << std::endl;
    std::string s = oss.str();
    if (!npu_logging::should_log(s)) {
        return;
    }
    std::cerr.write(s.c_str(), s.size());
    std::cerr.flush();
}

void Logger::debug(const char* format, ...)
{
    if (allow_level_ > LoggingLevel::DEBUG && !c10_npu::option::OptionsManager::isACLGlobalLogOn(ACL_DEBUG)) {
        return;
    }
    va_list args;
    va_start(args, format);
    if (allow_level_ <= LoggingLevel::DEBUG) {
        va_list args_cerr;
        va_copy(args_cerr, args);
        log(LoggingLevel::DEBUG, "DEBUG", BASE_PRINT_LIMIT, format, args_cerr);
        va_end(args_cerr);
    }
    if (c10_npu::option::OptionsManager::isACLGlobalLogOn(ACL_DEBUG)) {
        va_list args_plog;
        va_copy(args_plog, args);
        char buffer[BASE_PRINT_LIMIT] = {0};
        int prefix_len = snprintf(buffer, BASE_PRINT_LIMIT, "[PTA]:");
        if (prefix_len < BASE_PRINT_LIMIT) {
            vsnprintf(buffer + prefix_len, BASE_PRINT_LIMIT - prefix_len, format, args_plog);
        }
        va_end(args_plog);
        aclAppLog(ACL_DEBUG, __FILE__, __FUNCTION__, __LINE__, buffer, args_plog);
    }
    va_end(args);
}

void Logger::info(const char* format, ...)
{
    if (allow_level_ > LoggingLevel::INFO && !c10_npu::option::OptionsManager::isACLGlobalLogOn(ACL_INFO)) {
        return;
    }
    va_list args;
    va_start(args, format);
    if (allow_level_ <= LoggingLevel::INFO) {
        va_list args_cerr;
        va_copy(args_cerr, args);
        log(LoggingLevel::INFO, "INFO", BASE_PRINT_LIMIT, format, args_cerr);
        va_end(args_cerr);
    }
    if (c10_npu::option::OptionsManager::isACLGlobalLogOn(ACL_INFO)) {
        va_list args_plog;
        va_copy(args_plog, args);
        char buffer[BASE_PRINT_LIMIT] = {0};
        int prefix_len = snprintf(buffer, BASE_PRINT_LIMIT, "[PTA]:");
        if (prefix_len < BASE_PRINT_LIMIT) {
            vsnprintf(buffer + prefix_len, BASE_PRINT_LIMIT - prefix_len, format, args_plog);
        }
        va_end(args_plog);
        aclAppLog(ACL_INFO, __FILE__, __FUNCTION__, __LINE__, buffer, args_plog);
    }
}

void Logger::warn(const char* format, ...)
{
    if (allow_level_ > LoggingLevel::WARNING && !c10_npu::option::OptionsManager::isACLGlobalLogOn(ACL_WARNING)) {
        return;
    }
    va_list args;
    va_start(args, format);
    if (allow_level_ <= LoggingLevel::WARNING) {
        va_list args_cerr;
        va_copy(args_cerr, args);
        log(LoggingLevel::WARNING, "WARNING", BASE_PRINT_LIMIT, format, args_cerr);
        va_end(args_cerr);
    }
    if (c10_npu::option::OptionsManager::isACLGlobalLogOn(ACL_WARNING)) {
        va_list args_plog;
        va_copy(args_plog, args);
        char buffer[BASE_PRINT_LIMIT] = {0};
        int prefix_len = snprintf(buffer, BASE_PRINT_LIMIT, "[PTA]:");
        if (prefix_len < BASE_PRINT_LIMIT) {
            vsnprintf(buffer + prefix_len, BASE_PRINT_LIMIT - prefix_len, format, args_plog);
        }
        va_end(args_plog);
        aclAppLog(ACL_WARNING, __FILE__, __FUNCTION__, __LINE__, buffer, args_plog);
    }
    va_end(args);
}

void Logger::error(const char* format, ...)
{
    if (allow_level_ > LoggingLevel::ERROR && !c10_npu::option::OptionsManager::isACLGlobalLogOn(ACL_ERROR)) {
        return;
    }
    va_list args;
    va_start(args, format);
    if (allow_level_ <= LoggingLevel::ERROR) {
        va_list args_cerr;
        va_copy(args_cerr, args);
        log(LoggingLevel::ERROR, "ERROR", BASE_PRINT_LIMIT, format, args_cerr);
        va_end(args_cerr);
    }
    if (c10_npu::option::OptionsManager::isACLGlobalLogOn(ACL_ERROR)) {
        va_list args_plog;
        va_copy(args_plog, args);
        char buffer[BASE_PRINT_LIMIT] = {0};
        int prefix_len = snprintf(buffer, BASE_PRINT_LIMIT, "[PTA]:");
        if (prefix_len < BASE_PRINT_LIMIT) {
            vsnprintf(buffer + prefix_len, BASE_PRINT_LIMIT - prefix_len, format, args_plog);
        }
        va_end(args_plog);
        aclAppLog(ACL_ERROR, __FILE__, __FUNCTION__, __LINE__, buffer, args_plog);
    }
    va_end(args);
}

void Logger::critical(const char* format, ...)
{
    if (allow_level_ > LoggingLevel::CRITICAL && !c10_npu::option::OptionsManager::isACLGlobalLogOn(ACL_ERROR)) {
        return;
    }
    va_list args;
    va_start(args, format);
    if (allow_level_ <= LoggingLevel::CRITICAL) {
        va_list args_cerr;
        va_copy(args_cerr, args);
        log(LoggingLevel::CRITICAL, "CRITICAL", BASE_PRINT_LIMIT, format, args_cerr);
        va_end(args_cerr);
    }
    if (c10_npu::option::OptionsManager::isACLGlobalLogOn(ACL_ERROR)) {
        va_list args_plog;
        va_copy(args_plog, args);
        char buffer[BASE_PRINT_LIMIT] = {0};
        int prefix_len = snprintf(buffer, BASE_PRINT_LIMIT, "[PTA]:");
        if (prefix_len < BASE_PRINT_LIMIT) {
            vsnprintf(buffer + prefix_len, BASE_PRINT_LIMIT - prefix_len, format, args_plog);
        }
        va_end(args_plog);
        aclAppLog(ACL_ERROR, __FILE__, __FUNCTION__, __LINE__, buffer, args_plog);
    }
    va_end(args);
}

void Logger::long_debug(const char* format, ...)
{
    if (allow_level_ > LoggingLevel::DEBUG && !c10_npu::option::OptionsManager::isACLGlobalLogOn(ACL_DEBUG)) {
        return;
    }
    va_list args;
    va_start(args, format);
    if (allow_level_ <= LoggingLevel::DEBUG) {
        va_list args_cerr;
        va_copy(args_cerr, args);
        log(LoggingLevel::DEBUG, "DEBUG", LONG_PRINT_LIMIT, format, args_cerr);
        va_end(args_cerr);
    }
    if (c10_npu::option::OptionsManager::isACLGlobalLogOn(ACL_DEBUG)) {
        va_list args_plog;
        va_copy(args_plog, args);
        char buffer[LONG_PRINT_LIMIT] = {0};
        int prefix_len = snprintf(buffer, LONG_PRINT_LIMIT, "[PTA]:");
        if (prefix_len < LONG_PRINT_LIMIT) {
            vsnprintf(buffer + prefix_len, LONG_PRINT_LIMIT - prefix_len, format, args_plog);
        }
        va_end(args_plog);
        aclAppLog(ACL_DEBUG, __FILE__, __FUNCTION__, __LINE__, buffer, args_plog);
    }
    va_end(args);
}

void Logger::long_info(const char* format, ...)
{
    if (allow_level_ > LoggingLevel::INFO && !c10_npu::option::OptionsManager::isACLGlobalLogOn(ACL_INFO)) {
        return;
    }
    va_list args;
    va_start(args, format);
    if (allow_level_ <= LoggingLevel::INFO) {
        va_list args_cerr;
        va_copy(args_cerr, args);
        log(LoggingLevel::INFO, "INFO", LONG_PRINT_LIMIT, format, args_cerr);
        va_end(args_cerr);
    }
    if (c10_npu::option::OptionsManager::isACLGlobalLogOn(ACL_INFO)) {
        va_list args_plog;
        va_copy(args_plog, args);
        char buffer[LONG_PRINT_LIMIT] = {0};
        int prefix_len = snprintf(buffer, LONG_PRINT_LIMIT, "[PTA]:");
        if (prefix_len < LONG_PRINT_LIMIT) {
            vsnprintf(buffer + prefix_len, LONG_PRINT_LIMIT - prefix_len, format, args_plog);
        }
        va_end(args_plog);
        aclAppLog(ACL_INFO, __FILE__, __FUNCTION__, __LINE__, buffer, args_plog);
    }
    va_end(args);
}

void Logger::long_warn(const char* format, ...)
{
    if (allow_level_ > LoggingLevel::WARNING && !c10_npu::option::OptionsManager::isACLGlobalLogOn(ACL_WARNING)) {
        return;
    }
    va_list args;
    va_start(args, format);
    if (allow_level_ <= LoggingLevel::WARNING) {
        va_list args_cerr;
        va_copy(args_cerr, args);
        log(LoggingLevel::WARNING, "WARNING", LONG_PRINT_LIMIT, format, args_cerr);
        va_end(args_cerr);
    }
    if (c10_npu::option::OptionsManager::isACLGlobalLogOn(ACL_WARNING)) {
        va_list args_plog;
        va_copy(args_plog, args);
        char buffer[LONG_PRINT_LIMIT] = {0};
        int prefix_len = snprintf(buffer, LONG_PRINT_LIMIT, "[PTA]:");
        if (prefix_len < LONG_PRINT_LIMIT) {
            vsnprintf(buffer + prefix_len, LONG_PRINT_LIMIT - prefix_len, format, args_plog);
        }
        va_end(args_plog);
        aclAppLog(ACL_WARNING, __FILE__, __FUNCTION__, __LINE__, buffer, args_plog);
    }
    va_end(args);
}

void Logger::long_error(const char* format, ...)
{
    if (allow_level_ > LoggingLevel::ERROR && !c10_npu::option::OptionsManager::isACLGlobalLogOn(ACL_ERROR)) {
        return;
    }
    va_list args;
    va_start(args, format);
    if (allow_level_ <= LoggingLevel::ERROR) {
        va_list args_cerr;
        va_copy(args_cerr, args);
        log(LoggingLevel::ERROR, "ERROR", LONG_PRINT_LIMIT, format, args_cerr);
        va_end(args_cerr);
    }
    if (c10_npu::option::OptionsManager::isACLGlobalLogOn(ACL_ERROR)) {
        va_list args_plog;
        va_copy(args_plog, args);
        char buffer[LONG_PRINT_LIMIT] = {0};
        int prefix_len = snprintf(buffer, LONG_PRINT_LIMIT, "[PTA]:");
        if (prefix_len < LONG_PRINT_LIMIT) {
            vsnprintf(buffer + prefix_len, LONG_PRINT_LIMIT - prefix_len, format, args_plog);
        }
        va_end(args_plog);
        aclAppLog(ACL_ERROR, __FILE__, __FUNCTION__, __LINE__, buffer, args_plog);
    }
    va_end(args);
}

void Logger::long_critical(const char* format, ...)
{
    if (allow_level_ > LoggingLevel::CRITICAL && !c10_npu::option::OptionsManager::isACLGlobalLogOn(ACL_ERROR)) {
        return;
    }
    va_list args;
    va_start(args, format);
    if (allow_level_ <= LoggingLevel::CRITICAL) {
        va_list args_cerr;
        va_copy(args_cerr, args);
        log(LoggingLevel::CRITICAL, "CRITICAL", LONG_PRINT_LIMIT, format, args_cerr);
        va_end(args_cerr);
    }
    if (c10_npu::option::OptionsManager::isACLGlobalLogOn(ACL_ERROR)) {
        va_list args_plog;
        va_copy(args_plog, args);
        char buffer[LONG_PRINT_LIMIT] = {0};
        int prefix_len = snprintf(buffer, LONG_PRINT_LIMIT, "[PTA]:");
        if (prefix_len < LONG_PRINT_LIMIT) {
            vsnprintf(buffer + prefix_len, LONG_PRINT_LIMIT - prefix_len, format, args_plog);
        }
        va_end(args_plog);
        aclAppLog(ACL_ERROR, __FILE__, __FUNCTION__, __LINE__, buffer, args_plog);
    }
    va_end(args);
}

}
