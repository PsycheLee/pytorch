#include <iostream>
#include <sstream>
#include <string>
#include <cstdio>
#include <ctime>
#include <unordered_map>
#include <vector>
#include <iomanip>
#include <array>
#include <sys/syscall.h>
#include "torch_npu/csrc/logging/Logger.h"
#include "torch_npu/csrc/logging/LogContext.h"
#include "torch_npu/csrc/core/npu/npu_log.h"

namespace npu_logging {
static const int BASE_PRINT_LIMIT = 1024;
static const int LONG_PRINT_LIMIT = 4096;
static const int PREFIX_MAX_LEN = 256;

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

void Logger::log(LoggingLevel level, const int log_buffer_size, const char* file, uint32_t line, const char* format, va_list args)
{
    char* rankId_val = std::getenv("RANK");
    int64_t rank = (rankId_val != nullptr) ? strtol(rankId_val, nullptr, 10) : -1;
    // Get the mapping character for log level
    // levelChars index mapping: DEBUG(10)->0, INFO(20)->1, WARNING(30)->2, ERROR(40)->3, CRITICAL(50)->4
    // index calculation: (int)level / 10 - 1
    static const std::array<char, LOGGING_LEVEL_COUNT> levelChars = {'V', 'I', 'W', 'E', 'F'};
    char levelChar = levelChars[static_cast<int>(level) / 10 - 1];
    struct timespec ts = {0};
    clock_gettime(CLOCK_REALTIME, &ts);
    struct tm tm = {0};
    localtime_r(&ts.tv_sec, &tm);
    // Convert nanosecond to microsecond (keep 6 digits)
    long microsecond = ts.tv_nsec / 1000;
    std::string rank_str = (rank != -1) ? "rank:" + std::to_string(rank) + " " : "";

    char prefix[PREFIX_MAX_LEN] = {0};
    int prefix_len = snprintf(prefix, PREFIX_MAX_LEN, "%c%02d%02d %02d:%02d:%02d.%06ld %d %s:%d] %s", levelChar,
        tm.tm_mon + 1, tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec, microsecond, getpid(), file, line, rank_str.c_str());
    if (prefix_len < 0 || prefix_len >= PREFIX_MAX_LEN) {
        TORCH_NPU_WARN_ONCE("Failed to generate log prefix.");
        return;
    }

    char buffer[log_buffer_size] = {0};
    int buffer_len = vsnprintf(buffer, log_buffer_size, format, args);
    if (buffer_len < 0 || buffer_len >= log_buffer_size) {
        TORCH_NPU_WARN_ONCE("Failed to generate log message.");
        return;
    }

    std::ostringstream oss;
    oss << prefix << buffer << std::endl;
    std::string s = oss.str();

    if (!npu_logging::should_log(s)) {
        return;
    }

    std::cerr.write(s.c_str(), s.size());
    std::cerr.flush();
}

void Logger::debug(const char* file, uint32_t line, const char* format, ...)
{
    if (allow_level_ > LoggingLevel::DEBUG) {
        return;
    }
    va_list args;
    va_start(args, format);
    log(LoggingLevel::DEBUG, BASE_PRINT_LIMIT, file, line, func, format, args);
    va_end(args);
}

void Logger::info(const char* file, uint32_t line, const char* format, ...)
{
    if (allow_level_ > LoggingLevel::INFO) {
        return;
    }
    va_list args;
    va_start(args, format);
    log(LoggingLevel::INFO, BASE_PRINT_LIMIT, file, line, func, format, args);
    va_end(args);
}

void Logger::warn(const char* file, uint32_t line, const char* format, ...)
{
    if (allow_level_ > LoggingLevel::WARNING) {
        return;
    }
    va_list args;
    va_start(args, format);
    log(LoggingLevel::WARNING, BASE_PRINT_LIMIT, file, line, func, format, args);
    va_end(args);
}

void Logger::error(const char* file, uint32_t line, const char* format, ...)
{
    if (allow_level_ > LoggingLevel::ERROR) {
        return;
    }
    va_list args;
    va_start(args, format);
    log(LoggingLevel::ERROR, BASE_PRINT_LIMIT, file, line, func, format, args);
    va_end(args);
}

void Logger::critical(const char* file, uint32_t line, const char* format, ...)
{
    if (allow_level_ > LoggingLevel::CRITICAL) {
        return;
    }
    va_list args;
    va_start(args, format);
    log(LoggingLevel::CRITICAL, BASE_PRINT_LIMIT, file, line, func, format, args);
    va_end(args);
}

void Logger::long_debug(const char* file, uint32_t line, const char* format, ...)
{
    if (allow_level_ > LoggingLevel::DEBUG) {
        return;
    }
    va_list args;
    va_start(args, format);
    log(LoggingLevel::DEBUG, LONG_PRINT_LIMIT, file, line, func, format, args);
    va_end(args);
}

void Logger::long_info(const char* file, uint32_t line, const char* format, ...)
{
    if (allow_level_ > LoggingLevel::INFO) {
        return;
    }
    va_list args;
    va_start(args, format);
    log(LoggingLevel::INFO, LONG_PRINT_LIMIT, file, line, func, format, args);
    va_end(args);
}

void Logger::long_warn(const char* file, uint32_t line, const char* format, ...)
{
    if (allow_level_ > LoggingLevel::WARNING) {
        return;
    }
    va_list args;
    va_start(args, format);
    log(LoggingLevel::WARNING, LONG_PRINT_LIMIT, file, line, func, format, args);
    va_end(args);
}

void Logger::long_error(const char* file, uint32_t line, const char* format, ...)
{
    if (allow_level_ > LoggingLevel::ERROR) {
        return;
    }
    va_list args;
    va_start(args, format);
    log(LoggingLevel::ERROR, LONG_PRINT_LIMIT, file, line, func, format, args);
    va_end(args);
}

void Logger::long_critical(const char* file, uint32_t line, const char* format, ...)
{
    if (allow_level_ > LoggingLevel::CRITICAL) {
        return;
    }
    va_list args;
    va_start(args, format);
    log(LoggingLevel::CRITICAL, LONG_PRINT_LIMIT, file, line, func, format, args);
    va_end(args);
}

}
