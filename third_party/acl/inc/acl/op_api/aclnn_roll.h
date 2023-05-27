#ifndef OP_API_ACLNN_ROLL_H
#define OP_API_ACLNN_ROLL_H
 
#include "../acl_op_api.h"
 
#ifdef __cplusplus
extern "C" {
#endif
 
aclnnStatus aclnnRollGetWorkspaceSize(const aclTensor *x, const aclIntArray *shifts, const aclIntArray *dims,
                                      aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor);
 
aclnnStatus aclnnRoll(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);
 
#ifdef __cplusplus
}
#endif
 
#endif  // OP_API_ACLNN_ROLL_H