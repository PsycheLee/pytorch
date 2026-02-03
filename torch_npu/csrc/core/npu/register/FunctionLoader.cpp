#include <cstdlib>
#include <vector>
#include <string>
#include <sstream>
#include "torch_npu/csrc/core/npu/NPUException.h"
#include "torch_npu/csrc/core/npu/register/FunctionLoader.h"

namespace c10_npu {
namespace option {

static std::vector<std::string> split(const std::string &s, char delimiter) {
    std::vector<std::string> tokens;
    std::string token;
    std::istringstream tokenStream(s);
    while (std::getline(tokenStream, token, delimiter)) {
        if (!token.empty()) {
            tokens.push_back(token);
        }
    }
    return tokens;
}

// 新增工具函数：从LD_PRELOAD的so库中查找函数
static void* find_func_in_ld_preload(const std::string &funcName) {
    // 读取LD_PRELOAD环境变量
    const char* ld_preload = getenv("LD_PRELOAD");
    // 未配置LD_PRELOAD
    if (ld_preload == nullptr || strlen(ld_preload) == 0) {
        return nullptr;
    }
    // 分割LD_PRELOAD中的so路径
    std::vector<std::string> so_paths = split(ld_preload, ':');
    
    // 遍历每个so库，尝试查找函数
    for (const auto& so_path : so_paths) {
        // 以RTLD_LAZY（延迟解析）+ RTLD_LOCAL（符号仅当前句柄可见）打开so
        void* handle = dlopen(so_path.c_str(), RTLD_LAZY | RTLD_LOCAL);
        if (handle == nullptr) {
            dlerror();
            continue; 
        }
        // 查找目标函数
        void* func = dlsym(handle, funcName.c_str());
        if (func != nullptr) {
            dlclose(handle); 
            return func;
        }
        dlerror();
        dlclose(handle);
    }
    // LD_PRELOAD中未找到目标函数
    return nullptr;
}

FunctionLoader::FunctionLoader(const std::string &name, int flags)
{
    this->fileName = name + ".so";
    this->flags = flags;
}

FunctionLoader::~FunctionLoader()
{
    if (this->handle != nullptr) {
        dlclose(this->handle);
    }
}

void FunctionLoader::Set(const std::string &name)
{
    this->registry[name] = nullptr;
}

void *FunctionLoader::Get(const std::string &name)
{
    void* func_from_preload = find_func_in_ld_preload(name);
    if (func_from_preload != nullptr) {
        return func_from_preload;
    }
    
    if (this->handle == nullptr) {
        auto handle = dlopen(this->fileName.c_str(), this->flags);
        if (handle == nullptr) {
            AT_ERROR(dlerror());
            return nullptr;
        }
        this->handle = handle;
    }

    auto itr = registry.find(name);
    if (itr == registry.end()) {
        AT_ERROR("function(", name, ") is not registered.");
        return nullptr;
    }

    if (itr->second != nullptr) {
        return itr->second;
    }

    auto func = dlsym(this->handle, name.c_str());
    if (func == nullptr) {
        return nullptr;
    }
    this->registry[name] = func;
    return func;
}

namespace register_function {
FunctionRegister *FunctionRegister::GetInstance()
{
    static FunctionRegister instance;
    return &instance;
}
void FunctionRegister::Register(const std::string &name, ::std::unique_ptr<FunctionLoader> &ptr)
{
    std::lock_guard<std::mutex> lock(mu_);
    registry.emplace(name, std::move(ptr));
}

void FunctionRegister::Register(const std::string &name, const std::string &funcName)
{
    auto itr = registry.find(name);
    if (itr == registry.end()) {
        AT_ERROR(name, " library should register first.");
        return;
    }
    itr->second->Set(funcName);
}

void *FunctionRegister::Get(const std::string &soName, const std::string &funcName)
{
    auto itr = registry.find(soName);
    if (itr != registry.end()) {
        return itr->second->Get(funcName);
    }
    return nullptr;
}

FunctionRegisterBuilder::FunctionRegisterBuilder(const std::string &name, ::std::unique_ptr<FunctionLoader> &ptr) noexcept
{
    FunctionRegister::GetInstance()->Register(name, ptr);
}
FunctionRegisterBuilder::FunctionRegisterBuilder(const std::string &soName, const std::string &funcName) noexcept
{
    FunctionRegister::GetInstance()->Register(soName, funcName);
}
} // namespace register_function
} // namespace option
} // namespace c10_npu
