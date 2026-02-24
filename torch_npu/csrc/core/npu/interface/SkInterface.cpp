#include "SkInterface.h"
#include "torch_npu/csrc/core/npu/NPUException.h"
#include "torch_npu/csrc/core/npu/register/FunctionLoader.h"

namespace c10_npu {
namespace skapi {
#undef LOAD_FUNCTION
#define LOAD_FUNCTION(funcName) \
    REGISTER_FUNCTION(libascend_sk, funcName)
#undef GET_FUNC
#define GET_FUNC(funcName)           \
    GET_FUNCTION(libascend_sk, funcName)

REGISTER_LIBRARY(libascend_sk)
LOAD_FUNCTION(AclskOptimizeMdlRI)
LOAD_FUNCTION(AclskScopeBegin)
LOAD_FUNCTION(AclskScopeEnd)

aclError AclskOptimizeMdlRI(aclmdlRI modelRI, const aclskOptions *options)
{
    typedef aclError (*AclskOptimizeMdlRI)(aclmdlRI, const aclskOptions *);
    static AclskOptimizeMdlRI func = nullptr;
    if (func == nullptr) {
        func = (AclskOptimizeMdlRI) GET_FUNC(aclskOptimizeMdlRI);
    }

    TORCH_CHECK(func, "Failed to find function aclskOptimizeMdlRI", PTA_ERROR(ErrCode::NOT_FOUND));
    return func(modelRI, options);
}

aclError AclskScopeBegin(const char *scopeName, aclrtStream stream)
{
    typedef aclError (*AclskScopeBegin)(const char *, aclrtStream);
    static AclskScopeBegin func = nullptr;
    if (func == nullptr) {
        func = (AclskScopeBegin) GET_FUNC(aclskScopeBegin);
    }

    TORCH_CHECK(func, "Failed to find function aclskScopeBegin", PTA_ERROR(ErrCode::NOT_FOUND));
    return func(scopeName, stream);
}

aclError AclskScopeEnd(const char *scopeName, aclrtStream stream)
{
    typedef aclError (*AclskScopeEnd)(const char *, aclrtStream);
    static AclskScopeEnd func = nullptr;
    if (func == nullptr) {
        func = (AclskScopeEnd) GET_FUNC(aclskScopeEnd);
    }

    TORCH_CHECK(func, "Failed to find function aclskScopeEnd", PTA_ERROR(ErrCode::NOT_FOUND));
    return func(scopeName, stream);
}

} // namespace skapi
} // namespace c10_npu