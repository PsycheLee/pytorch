#ifndef OP_API_INC_INDEX_H_
#define OP_API_INC_INDEX_H_

#include "../acl_op_api.h"

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnIndex(void *workspace,
                       uint64_t workspaceSize,
                       aclOpExecutor *executor,
                       const aclrtStream stream);

aclnnStatus aclnnIndexGetWorkspaceSize(const aclTensor *self,
                                       const aclTensorList*indices,
                                       aclTensor *out,
                                       uint64_t *workspaceSize,
                                       aclOpExecutor **executor);
 
#ifdef __cplusplus
}
#endif 
#endif //OP_API_INC_INDEX_H_