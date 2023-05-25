#ifndef OP_API_OP_API_INC_LEVEL2_ALCNN_HISTC_OUT_H_
#define OP_API_OP_API_INC_LEVEL2_ALCNN_HISTC_OUT_H_

#include <acl/acl_base.h>
#include "../acl_op_api.h"

// using namespace op;

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnAdd的第一段接口，根据具体的计算流程，计算workspace大小。
 * @param [in] self: npu device侧的aclTensor，数据类型支持FLOAT、FLOAT16、DOUBLE支持非连续的Tensor，数据格式支持ND
 * @param [in] bins: 直方图bins的数量，数据类型INT32
 * @param [in] min: 直方图统计下限（包括），host侧的aclScalar，数据类型需要可转换成FLOAT的数据类型。
 * @param [in] max: 直方图统计上限（包括），host侧的aclScalar，数据类型需要可转换成FLOAT的数据类型。
 * @param [in] out: npu device侧的aclTensor，数据类型支持FLOAT、INT32。且数据类型是self可转化的数据类型。数据格式支持ND
 * @param [out] workspaceSize: 返回用户需要在npu device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
aclnnStatus aclnnHistcGetWorkspaceSize(const aclTensor *self, int32_t bins, const aclScalar *min, const aclScalar *max,
                                       aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor);

/**
 * @brief aclnnLogSoftmax的第二段接口，用于执行计算。
 * @param [in] workspace: 在npu device侧申请的workspace内存起址。
 * @param [in] workspaceSize: 在npu device侧申请的workspace大小，由第一段接口aclnnLogSoftmaxGetWorkspaceSize获取。
 * @param [in] stream: acl stream流。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
aclnnStatus aclnnHistc(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, const aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif  // OP_API_OP_API_INC_LEVEL2_ALCNN_HISTC_OUT_H_
