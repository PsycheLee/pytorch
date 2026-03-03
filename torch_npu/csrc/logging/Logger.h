#ifndef LOGGER_H
#define LOGGER_H

#include <string>
#include <cstdarg>
#include "torch_npu/csrc/core/npu/npu_log.h"

namespace npu_logging {

enum class LoggingLevel {
    DEBUG = 10,
    INFO = 20,
    WARNING = 30,
    ERROR = 40,
    CRITICAL = 50
};

class Logger {
public:
    Logger() = default;
    Logger(const std::string &name) : name_(name) {};
    ~Logger() = default;

    LoggingLevel getAllowLevel();
    void setAllowLevel(LoggingLevel level);
    void setQName(const std::string& qname);
    std::string getQName();
    void debug(const char* format, ...);
    void info(const char* format, ...);
    void warn(const char* format, ...);
    void error(const char* format, ...);
    void critical(const char* format, ...);
    void long_debug(const char* format, ...);
    void long_info(const char* format, ...);
    void long_warn(const char* format, ...);
    void long_error(const char* format, ...);
    void long_critical(const char* format, ...);

private:
    void log(LoggingLevel level, const std::string& levelStr, const int log_buffer_size, const char* format, va_list args);

    LoggingLevel allow_level_ = LoggingLevel::WARNING;
    std::string name_;
    std::string qname_;
};

static std::shared_ptr<npu_logging::Logger> loggerMem = npu_logging::logging().getLogger("torch_npu.memory");
static std::shared_ptr<npu_logging::Logger> loggerHccl = npu_logging::logging().getLogger("torch.distributed");

} // namespace npu_logging

// public macros for logging normal message
#define TORCH_NPU_LOGD(module, format, ...)                                     \
    do{                                                                         \
        if (module.getAllowLevel() <= npu_logging::LoggingLevel::DEBUG) {       \
            module->debug(format, ##__VA_ARGS__);                               \
        }                                                                       \
    } while (0);
#endif

#define TORCH_NPU_LOGI(module, format, ...)                                     \
    do{                                                                         \
        if (module.getAllowLevel() <= npu_logging::LoggingLevel::INFO) {        \
            module->info(format, ##__VA_ARGS__);                                \
        }                                                                       \
    } while (0);

#define TORCH_NPU_LOGW(module, format, ...)                                     \
    do{                                                                         \
        if (module.getAllowLevel() <= npu_logging::LoggingLevel::WARNING) {     \
            module->warn(format, ##__VA_ARGS__);                                \
        }                                                                       \
    } while (0);

#define TORCH_NPU_LOGE(module, format, ...)                                     \
    do{                                                                         \
        if (module.getAllowLevel() <= npu_logging::LoggingLevel::ERROR) {       \
            module->error(format, ##__VA_ARGS__);                               \
        }                                                                       \
    } while (0);

#define TORCH_NPU_LOGC(module, format, ...)                                     \
    do{                                                                         \
        if (module.getAllowLevel() <= npu_logging::LoggingLevel::CRITICAL) {    \
            module->critical(format, ##__VA_ARGS__);                            \
        }                                                                       \
    } while (0);


// public macros for logging long message
#define TORCH_NPU_LOGDL(module, format, ...)                                    \
    do{                                                                         \
        if (module.getAllowLevel() <= npu_logging::LoggingLevel::DEBUG) {       \
            module->long_debug(format, ##__VA_ARGS__);                          \
        }                                                                       \
    } while (0);
#endif

#define TORCH_NPU_LOGIL(module, format, ...)                                    \
    do{                                                                         \
        if (module.getAllowLevel() <= npu_logging::LoggingLevel::INFO) {        \
            module->long_info(format, ##__VA_ARGS__);                           \
        }                                                                       \
    } while (0);

#define TORCH_NPU_LOGWL(module, format, ...)                                    \
    do{                                                                         \
        if (module.getAllowLevel() <= npu_logging::LoggingLevel::WARNING) {     \
            module->long_warn(format, ##__VA_ARGS__);                           \
        }                                                                       \
    } while (0);

#define TORCH_NPU_LOGEL(module, format, ...)                                    \
    do{                                                                         \
        if (module.getAllowLevel() <= npu_logging::LoggingLevel::ERROR) {       \
            module->long_error(format, ##__VA_ARGS__);                          \
        }                                                                       \
    } while (0);

#define TORCH_NPU_LOGCL(module, format, ...)                                    \
    do{                                                                         \
        if (module.getAllowLevel() <= npu_logging::LoggingLevel::CRITICAL) {    \
            module->long_critical(format, ##__VA_ARGS__);                       \
        }                                                                       \
    } while (0);

// macros for log memory
#define TORCH_NPU_MEMORY_LOGD(format, ...)                                     \
    do {                                                                       \
        TORCH_NPU_LOGD(npu_logging::loggerMem, format, ##__VA_ARGS__);         \
        ASCEND_LOGD(format, ##__VA_ARGS__);                                    \
    } while (0);

#define TORCH_NPU_MEMORY_LOGI(format, ...)                                     \
    do {                                                                       \
        TORCH_NPU_LOGI(npu_logging::loggerMem, format, ##__VA_ARGS__);         \
        ASCEND_LOGI(format, ##__VA_ARGS__);                                    \
    } while (0);

#define TORCH_NPU_MEMORY_LOGW(format, ...)                                     \
    do {                                                                       \
        TORCH_NPU_LOGW(npu_logging::loggerMem, format, ##__VA_ARGS__);         \
        ASCEND_LOGW(format, ##__VA_ARGS__);                                    \
    } while (0);

#define TORCH_NPU_MEMORY_LOGE(format, ...)                                     \
    do {                                                                       \
        TORCH_NPU_LOGE(npu_logging::loggerMem, format, ##__VA_ARGS__);         \
        ASCEND_LOGE(format, ##__VA_ARGS__);                                    \
    } while (0);
        
#define TORCH_NPU_MEMORY_LOGC(format, ...)                                     \
    do {                                                                       \
        TORCH_NPU_LOGC(npu_logging::loggerMem, format, ##__VA_ARGS__);         \
        ASCEND_LOGE(format, ##__VA_ARGS__);                                    \
    } while (0);

// macros for log hccl
#define TORCH_NPU_HCCL_LOGD(format, ...)                                       \
    do {                                                                       \
        TORCH_NPU_LOGD(npu_logging::loggerHccl, format, ##__VA_ARGS__);        \
        ASCEND_LOGD(format, ##__VA_ARGS__);                                    \
    } while (0);

#define TORCH_NPU_HCCL_LOGI(format, ...)                                       \
    do {                                                                       \
        TORCH_NPU_LOGI(npu_logging::loggerHccl, format, ##__VA_ARGS__);        \
        ASCEND_LOGI(format, ##__VA_ARGS__);                                    \
    } while (0);

#define TORCH_NPU_HCCL_LOGW(format, ...)                                       \
    do {                                                                       \
        TORCH_NPU_LOGW(npu_logging::loggerHccl, format, ##__VA_ARGS__);        \
        ASCEND_LOGW(format, ##__VA_ARGS__);                                    \
    } while (0);

#define TORCH_NPU_HCCL_LOGE(format, ...)                                       \
    do {                                                                       \
        TORCH_NPU_LOGE(npu_logging::loggerHccl, format, ##__VA_ARGS__);        \
        ASCEND_LOGE(format, ##__VA_ARGS__);                                    \
    } while (0);

#define TORCH_NPU_HCCL_LOGC(format, ...)                                       \
    do {                                                                       \
        TORCH_NPU_LOGC(npu_logging::loggerHccl, format, ##__VA_ARGS__);        \
        ASCEND_LOGE(format, ##__VA_ARGS__);                                    \
    } while (0);
