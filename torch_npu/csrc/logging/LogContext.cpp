#include <iostream>
#include "torch_npu/csrc/logging/LogContext.h"

namespace npu_logging {

LogContext &LogContext::GetInstance()
{
    static LogContext instance;
    return instance;
}

// Locked from the Outside
void LogContext::GetAliasAndLevelByName(const std::string& name, std::string& alias, LoggingLevel& level)
{
    std::cout << "loggingTest GetAliasAndLevelByName nameKey is " << name << std::endl;
    std::string nameKey = name;
    level = allLevel_;
    alias = "";
    do {
        auto iterLevel = aliasLevels_.find(nameKey);
        if (iterLevel != aliasLevels_.end()) {
            level = static_cast<LoggingLevel>(iterLevel->second);
            alias = iterLevel->first;
            std::cout << "loggingTest GetAliasAndLevelByName nameKey is " << name << ", alias is" << alias << ", search level, second is " << iterLevel->second << std::endl;
            break;
        }
        auto pos = nameKey.rfind('.');
        if (pos == std::string::npos) {
            break;
        }
        nameKey = nameKey.substr(0, pos);
    } while (true);
}

void LogContext::setLogs(const std::unordered_map<std::string, int>& aliasLevels)
{
    std::lock_guard<std::mutex> lock(mutex_);
    aliasLevels_ = aliasLevels;
    auto iter = aliasLevels_.find("torch");
    if (iter != aliasLevels_.end()) {
        allLevel_ = static_cast<LoggingLevel>(iter->second);
        std::cout << "loggingTest setLogs allLevel_ is " << iter->second << std::endl;
    }
    for (auto iter = aliasLevels_.begin(); iter != aliasLevels_.end(); iter++) {
        std::cout << "loggingTest setLogs aliasLevels_ alias is " << iter->first << ", level is " << iter->second << std::endl;
    }
    for (auto iter = loggers_.begin(); iter != loggers_.end(); iter++) {
        LoggingLevel level = allLevel_;
        std::string alias = iter->second->getModuleAlias();
        if (alias.empty()) {
            GetAliasAndLevelByName(iter->first, alias, level);
            iter->second->setModuleAlias(alias);
        }
        auto iterLevel = aliasLevels_.find(alias);
        if (iterLevel != aliasLevels_.end()) {
            level = static_cast<LoggingLevel>(iterLevel->second);
        }
        iter->second->setAllowLevel(level);
        std::cout << "loggingTest setLogs name is " << iter->first << ", alias is " << alias << ", search level, second is " << static_cast<int>(level) << std::endl;
    }
}

std::shared_ptr<Logger> LogContext::getLogger(const std::string& name)
{
    std::lock_guard<std::mutex> lock(mutex_);
    auto iter = loggers_.find(name);
    if (iter != loggers_.end()) {
        return iter->second;
    }
    std::string alias;
    LoggingLevel level = allLevel_;
    GetAliasAndLevelByName(name, alias, level);
    std::shared_ptr<Logger> logger = std::make_shared<Logger>(name);
    logger->setAllowLevel(level);
    logger->setModuleAlias(alias);
    loggers_[name] = logger;
    std::cout << "loggingTest getLogger name is " << name << ", alias is" << alias << ", level is " << static_cast<int>(level) << std::endl;
    return logger;
}

}
