#ifndef OP_API_INC_UNAMPLE_BILINEAR_H_
#define OP_API_INC_UNAMPLE_BILINEAR_H_

#include "../acl_op_api.h"

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnUpsampleBilinear2D(void *workspace, uint64_t workspace_size, aclOpExecutor *executor, const aclrtStream stream);

aclnnStatus aclnnUpsampleBilinear2DGetWorkspaceSize(const aclTensor *self, const aclIntArray *output_size, const bool align_corners,
                                                    const double scales_h, const double scales_w, aclTensor *out, uint64_t *workspace_size,
                                                    aclOpExecutor **executor);
#ifdef __cplusplus
}
#endif

#endif  // OP_API_INC_UNAMPLE_BILINEAR_H_
