#pragma once
#include <string>
namespace c10_npu {
namespace mocker {
int Launch(void *raw_data);

void *Get(const std::string &soName, const std::string &funcName);

bool Enabled();
} // namespace mocker
} // namespace c10_npu