#pragma once

#include "third_party/sk/superkernel_opt_options.h"

namespace c10_npu {
namespace skapi {
/**
 * This API is used to call aclskOptimizeMdlRI.
*/
aclError AclskOptimizeMdlRI(aclmdlRI model, const aclskOptions *options);

/**
 * This API is used to call aclskScopeBegin.
*/
aclError AclskScopeBegin(const char *scopeName, aclrtStream stream);

/**
 * This API is used to call aclskScopeBegin.
*/
aclError AclskScopeEnd(const char *scopeName, aclrtStream stream);
} // namespace skapi
} // namespace c10_npu