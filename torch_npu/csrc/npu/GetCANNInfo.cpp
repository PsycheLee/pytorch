#include <iostream>
#include "torch_npu/csrc/npu/GetCANNInfo.h"
#include "torch_npu/csrc/core/npu/register/FunctionLoader.h"
#include "torch_npu/csrc/core/npu/NPUException.h"
#include "third_part/acl/inc/acl/acl.h"

using namespace std;

#undef LOAD_FUNCTION
#define LOAD_FUNCTION(funcName) \
  REGISTER_FUNCTION(libascendcl, funcName)
#undef GET_FUNC
#define GET_FUNC(funcName)              \
  GET_FUNCTION(libascendcl, funcName)

REGISTER_LIBRARY(libascendcl)
LOAD_FUNCTION(aclsyGetCANNVersion)

std::unordered_map<std::string, aclCANNPackageName> packageNameMap = {
    {"CANN", ACL_PKG_NAME_CANN},
    {"RUNTIME", ACL_PKG_NAME_RUNTIME},
    {"COMPILE", ACL_PKG_NAME_COMPILE},
    {"HCCL", ACL_PKG_NAME_HCCL},
    {"TOOLKIT", ACL_PKG_NAME_TOOLKIT},
    {"OPP", ACL_PKG_NAME_OPP},
    {"OPP_KERNEL", ACL_PKG_NAME_OPP_KERNEL},
    {"DRIVER", ACL_PKG_NAME_DRIVER}
};

void checkMode(auto it) {
    if (it == packageNameMap.end()) {
        TORCH_CHECK(false, "mode should be selected from [\"CANN\", \"RUNTIME\", \"COMPILE\", \"HCCL\", \"TOOLKIT\", \"OPP\", \"OPP_KERNEL\", \"DRIVER\"]", PTA_ERROR(ErrCode::VALUE));
    }
}

double VersionToNum(std::string versionStr) {
    std::smatch results;
    int a = -1;
    int b = -1;
    int c = -1;
    int d = -51;
    int g = -1;
    int f = 0;
    if (std::regex_match(versionStr, results, std::regex("([0-9]+).([0-9]+).RC([0-9]+)"))) {
        a = stoi(results[1]);
        b = stoi(results[2]);
        d = stoi(results[3]);
    } else if (std::regex_match(versionStr, results, std::regex("([0-9]+).([0-9]+).([0-9]+)"))) {
        a = stoi(results[1]);
        b = stoi(results[2]);
        c = stoi(results[3]);
    } else if (std::regex_match(versionStr, results, std::regex("([0-9]+).([0-9]+).T([0-9]+)"))) {
        a = stoi(results[1]);
        b = stoi(results[2]);
        g = stoi(results[3]);
    } else if (std::regex_match(versionStr, results, std::regex("([0-9]+).([0-9]+).RC([0-9]+).alpha([0-9]+)"))) {
        a = stoi(results[1]);
        b = stoi(results[2]);
        d = stoi(results[3]);
        f = stoi(results[4]);
    } else {
        TORCH_CHECK(false, "Version: " + versionStr + " is invalid."， PTA_ERROR(ErrCode::VALUE));
    }

    double num;
    num = ((a+1) * 100000000) + ((b+1) * 1000000) + ((c+1) * 10000) + ((d+1) * 100 + 5000) + ((g+1) * 100) - (100 - f);
    return num;
}

aclError AclsysGetCANNVersion(aclCANNPackageName name, aclsyGetCANNVersion *version) {
    typedef aclError(*aclsyGetCANNVersionFunc)(aclCANNPackageName, aclsyGetCANNVersion *);
    static aclsyGetCANNVersionFunc func = nullptr;
    if (func == nullptr) {
        func = (aclsysGetCANNVersionFunc)GET_FUNC(aclsysGetCANNVersion);
    }
    if (func == nullptr) {
        return ACL_ERROR_RT_FEATURE_NOT_SUPPORT;
    }
    return func(name, version);
}

std::string GetCANNVersion(std::string mode) {
    auto find_mode = packageNameMap.find(mode);
    checkMode(find_mode);
    aclCANNPackageName name = find_mode->second;
    aclsyGetCANNVersion version;
    aclError ret = AclsysGetCANNVersion(name, &version);
    if (ret == ACL_ERROR_RT_FEATURE_NOT_SUPPORT) {
        TORCH_NPU_WARN_ONCE("Failed to find function aclsysGetCANNVersion");
        return "";
    }
    std::string mode_version = version.version;
    return mode_version;
}

bool CurrentVersionNotLess(std::string boundaryVersion, std::string mode) {
    std::string baseVersion = "8.1.RC1";
    if (boundaryVersion.compare(baseVersion) < 0 ) {
        TORCH_CHECK(false, "When the boundaryVersion is less than \"8.1.RC1\", this function is not supported.", PTA_ERROR(ErrCode::VALUE));
    }
    auto find_mode = packageNameMap.find(mode);
    checkMode(find_mode);
    aclCANNPackageName name = find_mode->second;
    aclError ret = AclsysGetCANNVersion(name, &version);

    double current_num = -1000.0;
    if (ret != ACL_ERROR_RT_FEATURE_NOT_SUPPORT) {
        std::string currentVersion = version.version;
        current_num = VersionToNum(currentVersion);
    } else {
        return false;
    }

    double boundary_num = VersionToNum(boundaryVersion);

    if (current_num >= boundary_num) {
        return true;
    } else {
        return false;
    }

}



