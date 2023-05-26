#ifndef OP_API_INC_CONCAT_H_
#define OP_API_INC_CONCAT_H_

#include "../acl_op_api.h"

#ifdef __cplusplus
extern "C" {
#endif


aclnnStatus aclnnConcatGetWorkspaceSize(const aclTensorList *inputs, const aclTensor *out,
    const aclScalar *dim, uint64_t& workspace_size, aclOpExecutor **executor);

aclnnStatus aclnnConcat(void *workspace, uint64_t workspace_size,
                               const aclrtStream stream, aclOpExecutor *executor);

#ifdef __cplusplus
}
#endif

#endif // OP_API_INC_CONCAT_H_
