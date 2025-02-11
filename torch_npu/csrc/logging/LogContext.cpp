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
    aliasToModule_["torch.distributed"] = "distributed";
    aliasToModule_["torch._dynamo.backends.distributed"] = "distributed";
    aliasToModule_["torch.nn.parallel.distributed"] = "distributed";
    aliasToModule_["torch_npu.distributed"] = "distributed";
    aliasToModule_["torch_npu.delivery"] = "delivery";
    aliasToModule_["torch_npu.memory"] = "memory";
}

void LogContext::addLoggerName(const std::string& module, const std::list<std::string>& aliases)
{
    std::lock_guard<std::mutex> lock(mutex_);
    for (auto alias : aliases) {
        aliasToModule_[alias] = module;
        std::cout << "loggingTest addLoggerName alias is " << alias << ", module is " << module << std::endl;
    }
}

void LogContext::setLogs(int allLevel, const std::unordered_map<std::string, int>& moduleLevels)
{
    std::lock_guard<std::mutex> lock(mutex_);
    allLevel_ = static_cast<LoggingLevel>(allLevel);
    std::cout << "loggingTest setLogs allLevel_ is " << allLevel << std::endl;
    moduleLevels_ = moduleLevels;
    for (auto iter = moduleLevels_.begin(); iter != moduleLevels_.end(); iter++) {
        std::cout << "loggingTest setLogs logger is " << iter->first << ", second is" << iter->second << std::endl;
    }
    for (auto iter = loggers_.begin(); iter != loggers_.end(); iter++) {
        LoggingLevel level = allLevel_;
        auto iterLevel = moduleLevels_.find(iter->second->getModule());
        if (iterLevel != moduleLevels_.end()) {
            level = static_cast<LoggingLevel>(iterLevel->second);
        }
        iter->second->setAllowLevel(level);
    }
}

std::shared_ptr<Logger> LogContext::getLogger(const std::string& name)
{
    std::lock_guard<std::mutex> lock(mutex_);
    auto iter = loggers_.find(name);
    if (iter != loggers_.end()) {
        return iter->second;
    }
    std::string nameKey = name;
    std::string module;
    LoggingLevel level = allLevel_;
    do {
        auto iter = aliasToModule_.find(nameKey);
        std::cout << "loggingTest getLogger nameKey is " << name << ", start search" << std::endl;
        if (iter != aliasToModule_.end()) {
            std::cout << "loggingTest getLogger nameKey is " << name << ", search success, second is" << iter->second << std::endl;
            module = iter->second;
            auto iterLevel = moduleLevels_.find(module);
            if (iterLevel != moduleLevels_.end()) {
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
    std::shared_ptr<Logger> logger = std::make_shared<Logger>(name);
    logger->setAllowLevel(level);
    logger->setModule(module);
    loggers_[name] = logger;
    std::cout << "loggingTest getLogger name is " << name << ", level is " << static_cast<int>(level) << std::endl;
    return logger;
}

}
