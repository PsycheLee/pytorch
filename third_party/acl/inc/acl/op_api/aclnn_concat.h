#ifndef OP_API_INC_CONCAT_H_
#define OP_API_INC_CONCAT_H_

#include "base_common.h"
#include "common/op_api.h"

namespace aclop {

Status aclnnConcatGetWorkspaceSize(const aclTensorList *inputs, const aclTensor *out,
    const aclScalar *dim, uint64_t& workspace_size, OpExecutor **executor);

Status aclnnConcat(void *workspace, uint64_t workspace_size,
                               const aclrtStream stream, OpExecutor *executor);

}; // namespace aclop