#ifndef LOGCONTEXT_H
#define LOGCONTEXT_H

#include <mutex>
#include <list>
#include <unordered_map>

#include "torch_npu/csrc/core/npu/NPUMacros.h"
#include "torch_npu/csrc/logging/Logger.h"

namespace npu_logging {
class LogContext {
public:
    LogContext();

    ~LogContext() = default;

    Logger getLogger(const std::string& name = "");
    static LogContext& GetInstance();
    void addLoggerName(const std::string& logger, const std::list<std::string>& names);
    void setLogs(int allLevel, const std::unordered_map<std::string, int>& loggerLevels);

private:
    std::mutex mutex_;
    std::unordered_map<std::string, int> loggerLevels_;
    // loggername - module
    std::unordered_map<std::string, std::string> loggerNames_;
    LoggingLevel allLevel_ = LoggingLevel::WARNING;
};

C10_NPU_API inline LogContext& logging()
{
    return LogContext::GetInstance();
}

}

#endif
