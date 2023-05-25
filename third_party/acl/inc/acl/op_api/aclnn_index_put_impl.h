#ifndef OP_API_INC_INDEX_PUT_H_
#define OP_API_INC_INDEX_PUT_H_

#include "../acl_op_api.h"

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnIndexPutImpl(void *workspace,
                                 uint64_t workspace_size,
                                 aclOpExecutor *executor,
                                 const aclrtStream stream);

aclnnStatus aclnnIndexPutImplGetWorkspaceSize(const aclTensor *selfRef,
                                              const aclTensorList *indices,
                                              const aclTensor *values,
                                              const bool accumulate,
                                              const bool unsafe,
                                              uint64_t *workspace_size,
                                              aclOpExecutor **executor);
#ifdef __cplusplus
}
#endif

#endif  // OP_API_INC_ADD_H_
