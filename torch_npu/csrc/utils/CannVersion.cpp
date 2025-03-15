#include <string>
#include <vector>
#include "torch_npu/csrc/utils/CannVersion.h"

namespace torch_npu {
namespace utils {
// 比较cann版本
bool IsCannVersionSufficient(const std::string& v1, const int major, const int minor)
{
    const char delimiter = '.';
    std::vector<int> versionNum1;
    int pos = 0;
    std::string::const_iterator it = v1.begin();
    // verson consists of 4 parts: major,minor,release,patch
    // start from 8.1 and 25.0
    // get major
    if ((pos = v1.find(delimiter, pos) != std::string::npos)) {
        versionNum1.push_back(std::stoi(v1.substr(it - v1.begin(), pos)));
        it = v1.begin() + pos + 1;
    }
    // get minor
    pos = v1.find(delimiter, pos);
    versionNum1.push_back(std::stoi(v1.substr(it - v1.begin(), pos)));
    // compare cann version, only for major and minor. e.g. 8.1, 8 is major , 1 is minor.
    if (versionNum1.size() < 2) {
        return false;
    }
    if (versionNum1[0] < major) {
        return false;
    }
    if (versionNum1[0] > major) {
        return true;
    }
    if (versionNum1[1] >= minor) {
        return true;
    } else {
        return false;
    }
}
} // namespace utils
} // namespace torch_npu
