#ifndef LOGGER_H
#define LOGGER_H

#include <string>
#include <sstream>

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

    void setAllowLevel(LoggingLevel level);
    void setModule(const std::string& module);
    std::string getModule();
    void debug(const char* format, ...);
    void info(const char* format, ...);
    void warn(const char* format, ...);
    void error(const char* format, ...);
    void critical(const char* format, ...);

private:
    void log(LoggingLevel level, const char* format, ...);

    LoggingLevel allow_level_ = LoggingLevel::WARNING;
    std::string name_;
    std::string module_;
};

}

#endif
