#include "DcmiInterface.h"

#include <dlfcn.h>
#include <unordered_map>

#include "torch_npu/csrc/core/npu/register/FunctionLoader.h"
#include "torch_npu/csrc/core/npu/NPUException.h"

#include "third_party/dcmi/dcmi_interface_api.h"


namespace c10_npu {
namespace dcmi {

std::unordered_map<std::string, void*> dcmi_funcs;

void* get_dcmi_func(char* name) {
    static auto handle = dlopen("libdcmi.so", RTLD_LAZY | RTLD_GLOBAL);
    if (handle == nullptr) {
      TORCH_NPU_WARN_ONCE("open file error:", dlerror());
      return nullptr;
    }
    auto it = dcmi_funcs.find(name);
    if (it != dcmi_funcs.end()) {
        return it->second;
    }
    auto func = dlsym(handle, name);
    if (func == nullptr) {
        TORCH_NPU_WARN("read dcmi function failed, function:", name);
    }
    dcmi_funcs[name] = func;
    return func;
}

int DcmiGetDriverVersion(char *driver_ver, unsigned int len)
{
    typedef int(*dcmiGetDriverVersion)(char *, unsigned int);
    static dcmiGetDriverVersion func = nullptr;
    if (func == nullptr) {
        func = (dcmiGetDriverVersion)get_dcmi_func("dcmi_get_driver_version");
        if (func == nullptr) {
            return -1;
        }
    }
    return func(driver_ver, len);
}

}
}
