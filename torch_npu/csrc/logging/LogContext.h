#ifndef LOGCONTEXT_H
#define LOGCONTEXT_H

#include <mutex>
#include <memory>
#include <list>
#include <unordered_map>

#include "torch_npu/csrc/core/npu/NPUMacros.h"
#include "torch_npu/csrc/logging/Logger.h"

namespace npu_logging {
class LogContext {
public:
    LogContext();

    ~LogContext() = default;

    std::shared_ptr<Logger> getLogger(const std::string& name = "");
    static LogContext& GetInstance();
    void addLoggerName(const std::string& module, const std::list<std::string>& aliases);
    void setLogs(int allLevel, const std::unordered_map<std::string, int>& moduleLevels);

private:
    std::mutex mutex_;
    std::unordered_map<std::string, int> moduleLevels_;
    // alias - module
    std::unordered_map<std::string, std::string> aliasToModule_;
    LoggingLevel allLevel_ = LoggingLevel::WARNING;
    std::unordered_map<std::string, std::shared_ptr<Logger>> loggers_;
};

C10_NPU_API inline LogContext& logging()
{
    return LogContext::GetInstance();
}

}

#endif
