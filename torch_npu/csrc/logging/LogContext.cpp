#include <iostream>
#include "torch_npu/csrc/logging/LogContext.h"

namespace npu_logging {

LogContext &LogContext::GetInstance()
{
    static LogContext instance;
    return instance;
}

LogContext::LogContext()
{
    std::lock_guard<std::mutex> lock(mutex_);
    loggerNames_["torch.distributed"] = "distributed";
    loggerNames_["torch._dynamo.backends.distributed"] = "distributed";
    loggerNames_["torch.nn.parallel.distributed"] = "distributed";
    loggerNames_["torch_npu.distributed"] = "distributed";
}

void LogContext::addLoggerName(const std::string& logger, const std::list<std::string>& names)
{
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto name : names) {
        loggerNames_[name] = logger;
        std::cout << "loggingTest addLoggerName name is " << name << ", logger is " << logger << std::endl;
    }
}

void LogContext::setLogs(int allLevel, const std::unordered_map<std::string, int>& loggerLevels)
{
    std::lock_guard<std::mutex> lock(mutex_);
    allLevel_ = static_cast<LoggingLevel>(allLevel);
    std::cout << "loggingTest setLogs allLevel_ is " << allLevel << std::endl;
    loggerLevels_ = loggerLevels;
    for (auto iter = loggerLevels_.begin(); iter != loggerLevels_.end(); iter++) {
        std::cout << "loggingTest setLogs logger is " << iter->first << ", second is" << iter->second << std::endl;
    }
}

Logger LogContext::getLogger(const std::string& name)
{
    std::lock_guard<std::mutex> lock(mutex_);
    std::string nameKey = name;
    LoggingLevel level = allLevel_;
    do {
        auto iter = loggerNames_.find(nameKey);
        std::cout << "loggingTest getLogger nameKey is " << name << ", start search" << std::endl;
        if (iter != loggerNames_.end()) {
            std::cout << "loggingTest getLogger nameKey is " << name << ", search success, second is" << iter->second << std::endl;
            auto iterLevel = loggerLevels_.find(iter->second);
            if (iterLevel != loggerLevels_.end()) {
                level = static_cast<LoggingLevel>(iterLevel->second);
                std::cout << "loggingTest getLogger nameKey is " << name << ", search level, second is" << iterLevel->second << std::endl;
            }
            break;
        }
        auto pos = nameKey.rfind('.');
        if (pos == std::string::npos) {
            break;
        }
        nameKey = nameKey.substr(0, pos);
    } while (true);
    Logger logger(name);
    logger.setAllowLevel(level);
    std::cout << "loggingTest getLogger name is " << name << ", level is " << static_cast<int>(level) << std::endl;
    return logger;
}

}
