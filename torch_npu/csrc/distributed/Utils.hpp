#pragma once

#include <iostream>
#include <string>

#include <string>
#include <tuple>
#include <vector>

namespace c10d_npu {

#define C10D_ENV_NOT_SET (-2)

inline int parseEnvVarInt(const char* envVarName)
{
    char* stringValue = std::getenv(envVarName);
    if (stringValue != nullptr) {
        int val;
        try {
            val = std::stoi(stringValue);
        } catch (std::exception& e) {
            TORCH_CHECK(
                false,
                "Invalid value for environment variable: " + std::string(envVarName));
        }
        return val;
    }
    return C10D_ENV_NOT_SET;
}

inline bool parseEnvVarFlag(const char* envVarName)
{
    int val = parseEnvVarInt(envVarName);
    if (val == 1) {
        return true;
    } else if (val == 0 || val == C10D_ENV_NOT_SET) {
        return false;
    }
    TORCH_CHECK(
        false,
        "Invalid value for environment variable: " + std::string(envVarName));
    return false;
}

inline int parseEnvVarIntDefault(const char* envVarName, int defaultVal)
{
    int val = parseEnvVarInt(envVarName);
    if (val == C10D_ENV_NOT_SET) {
        return defaultVal;
    }
    return val;
}

}
