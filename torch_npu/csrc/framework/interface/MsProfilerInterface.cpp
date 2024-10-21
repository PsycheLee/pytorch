#include "torch_npu/csrc/core/npu/NPUException.h"
#include "torch_npu/csrc/framework/interface/MsProfilerInterface.h"
#include "torch_npu/csrc/core/npu/register/FunctionLoader.h"
#include "third_party/acl/inc/acl/acl_prof.h"

namespace at_npu {
namespace native {

#undef LOAD_FUNCTION
#define LOAD_FUNCTION(funcName) \
  REGISTER_FUNCTION(libmsprofiler, funcName)
#undef GET_FUNC
#define GET_FUNC(funcName)              \
  GET_FUNCTION(libmsprofiler, funcName)


REGISTER_LIBRARY(libmsprofiler)
LOAD_FUNCTION(aclprofSetConfig)
LOAD_FUNCTION(aclprofGetSupportedFeatures)
LOAD_FUNCTION(aclprofMarkEx)
LOAD_FUNCTION(aclprofCreateStamp)
LOAD_FUNCTION(aclprofDestroyStamp)
LOAD_FUNCTION(aclprofSetStampTraceMessage)
LOAD_FUNCTION(aclprofMark)


aclError AclprofSetConfig(aclprofConfigType configType, const char* config, size_t configLength) {
    typedef aclError(*AclprofSetConfigFunc)(aclprofConfigType, const char *, size_t);
    static AclprofSetConfigFunc func = nullptr;
    if (func == nullptr) {
        func = (AclprofSetConfigFunc)GET_FUNC(aclprofSetConfig);
        if (func == nullptr) {
            return ACL_ERROR_PROF_MODULES_UNSUPPORTED;
        }
    }
    TORCH_CHECK(func, "Failed to find function ", "aclprofSetConfig", PROF_ERROR(ErrCode::NOT_FOUND));
    return func(configType, config, configLength);
}

aclError AclprofGetSupportedFeatures(size_t* featuresSize, void** featuresData)
{
    typedef aclError(*AclprofGetSupportedFeaturesFunc)(size_t*, void**);
    static AclprofGetSupportedFeaturesFunc func = nullptr;
    if (func == nullptr) {
        func = (AclprofGetSupportedFeaturesFunc)GET_FUNC(aclprofGetSupportedFeatures);
        if (func == nullptr) {
            return ACL_ERROR_PROF_MODULES_UNSUPPORTED;
        }
    }
    return func(featuresSize, featuresData);
}

aclError AclProfilingMarkEx(const char *msg, size_t msgLen, aclrtStream stream)
{
    typedef aclError (*aclprofMarkExFunc) (const char *, size_t, aclrtStream);
    static aclprofMarkExFunc func = nullptr;
    if (func == nullptr) {
        func = (aclprofMarkExFunc)GET_FUNC(aclprofMarkEx);
        if (func == nullptr) {
            return ACL_ERROR_PROF_MODULES_UNSUPPORTED;
        }
    }
    TORCH_CHECK(func, "Failed to find function ", "aclprofMarkEx", PROF_ERROR(ErrCode::NOT_FOUND));
    return func(msg, msgLen, stream);
}

void* AclprofCreateStamp()
{
    typedef void* (*aclprofCreateStampFunc) ();
    static aclprofCreateStampFunc func = nullptr;
    if (func == nullptr) {
        func = (aclprofCreateStampFunc)GET_FUNC(aclprofCreateStamp);
        if (func == nullptr) {
            return nullptr;
        }
    }
    TORCH_CHECK(func, "Failed to find function ", "aclprofCreateStamp", PROF_ERROR(ErrCode::NOT_FOUND));
    return func();
}

void AclprofDestroyStamp(void *stamp)
{
    typedef void (*aclprofDestroyStampFunc) (void *);
    static aclprofDestroyStampFunc func = nullptr;
    if (func == nullptr) {
        func = (aclprofDestroyStampFunc)GET_FUNC(aclprofDestroyStamp);
        if (func == nullptr) {
            return;
        }
    }
    TORCH_CHECK(func, "Failed to find function ", "aclprofDestroyStamp", PROF_ERROR(ErrCode::NOT_FOUND));
    func(stamp);
}

aclError AclprofSetStampTraceMessage(void *stamp, const char *message, uint32_t msgLen)
{
    typedef aclError (*aclprofSetStampTraceMessageFunc) (void *, const char*, uint32_t);
    static aclprofSetStampTraceMessageFunc func = nullptr;
    if (func == nullptr) {
        func = (aclprofSetStampTraceMessageFunc)GET_FUNC(aclprofSetStampTraceMessage);
        if (func == nullptr) {
            return ACL_ERROR_PROF_MODULES_UNSUPPORTED;
        }
    }
    TORCH_CHECK(func, "Failed to find function ", "aclprofSetStampTraceMessage", PROF_ERROR(ErrCode::NOT_FOUND));
    return func(stamp, message, msgLen);
}

aclError AclprofMark(void *stamp)
{
    typedef aclError (*aclprofMarkFunc) (void *);
    static aclprofMarkFunc func = nullptr;
    if (func == nullptr) {
        func = (aclprofMarkFunc)GET_FUNC(aclprofMark);
        if (func == nullptr) {
            return ACL_ERROR_PROF_MODULES_UNSUPPORTED;
        }
    }
    TORCH_CHECK(func, "Failed to find function ", "aclprofMark", PROF_ERROR(ErrCode::NOT_FOUND));
    return func(stamp);
}

}
}
