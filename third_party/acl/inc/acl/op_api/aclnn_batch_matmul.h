
#ifndef OP_API_ACLNN_BATCHMATMUL_H
#define OP_API_ACLNN_BATCHMATMUL_H

#include "../acl_op_api.h"

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnBatchMatMulGetWorkspaceSize(const aclTensor *self, const aclTensor *mat2, aclTensor *out,
                                             int8_t cubeMathType, uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnBatchMatMul(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);

const aclTensor *ExecBatchMatmulOp(const aclTensor *self, const aclTensor *mat2, aclTensor *out, bool adjX1, bool adjX2,
                                   int8_t cubeMathType, aclOpExecutor *executor);

#ifdef __cplusplus
}
#endif

#endif  // OP_API_ACLNN_BATCHMATMUL_H