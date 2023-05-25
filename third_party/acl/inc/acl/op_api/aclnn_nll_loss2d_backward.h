/**
 * Copyright (c) Huawei Technologies Co., Ltd. 2023. All rights reserved.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 * http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */
#ifndef OP_API_INC_NLL_LOSS2D_BACKWARD_H_
#define OP_API_INC_NLL_LOSS2D_BACKWARD_H_

#include "../acl_op_api.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnNLLLoss2dBackward的第一段接口，根据具体的计算流程，计算workspace大小。
 *
 * 算子功能：完成加法计算
 * 计算公式：
 * $$ 
 *
 * 实现说明：
 * api计算的基本路径：
 * ```mermaid
 * graph LR
 *  A[(self)] -->B([Contiguous]) -->D([Transpose]) -->E([Reshape]) -->  L([NLLLossGrad])
 *  F[(target)] -->G([Contiguous]) --> Q([Cast])-->H([Reshape]) -->  L([NLLLossGrad])
 *  C[(gradOutput)] -->X([Contiguous]) -->Y{reduction == 'none'}--是--->Z([Reshape]) -->  L([NLLLossGrad])
 *  Y{reduction == 'none'}--否---> L([NLLLossGrad])
 *  I[(weight)] --> J([Contiguous]) --> L([NLLLossGrad])
 *  K((reduction)) --> L([NLLLossGrad])
 *  U((ignoreIndex)) --> L([NLLLossGrad])
 *  M[(totalWeight)] -->  L([NLLLossGrad]) -->O([Reshape]) -->P([Transpose]) --> N[(out)]
 *  ```
 *
 * @param [in] gradOutput：npu device侧的aclTensor，shape为三维（第一维是N）或者一维（且元素个数为1），数据类型支持FLOAT16、BFLOAT16、FLOAT、FlOAT64、INT8、UINT8、INT16、INT32、INT64、BOOL、COMPLEX64、COMPLEX128。支持非连续的Tensor，数据格式支持ND（参考）。
 * @param [in] self：npu device侧的aclTensor，shape为四维，第一维是N，第二维是C，数据类型支持FLOAT16、BFLOAT16、FLOAT、FlOAT64、INT8、UINT8、INT16、INT32、INT64、BOOL、COMPLEX64、COMPLEX128。支持非连续的Tensor，数据格式支持ND（参考）。
 * @param [in] target：npu device侧的aclTensor，shape为三维，第一维是N，数据类型支持INT64。支持非连续的Tensor，数据格式支持ND（参考）。
 * @param [in] weight：npu device侧的aclTensor，shape为(C, )，数据类型支持FLOAT16、BFLOAT16、FLOAT、FlOAT64、INT8、UINT8、INT16、INT32、INT64、BOOL、COMPLEX64、COMPLEX128。支持非连续的Tensor，数据格式支持ND（参考）。
 * @param [in] reduction：host侧的int64_t，指定要应用到输出的缩减。支持 'none' | 'mean' | 'sum'。'none' 表示不应用减少，'mean' 表示输出的总和将除以输出中的元素数，'sum' 表示输出将被求和。
 * @param [in] ignoreIndex：host侧的int64_t，指定一个被忽略且不影响输入梯度的目标值。
 * @param [in] totalWeight：npu device侧的aclTensor，数据类型支持FLOAT16、BFLOAT16、FLOAT、FlOAT64、INT8、UINT8、INT16、INT32、INT64、BOOL、COMPLEX64、COMPLEX128。数据类型为与weight相同，shape为(1, )，数据格式支持ND（参考），且数据格式需要与self一致。
 * @param [out] out：npu device侧的aclTensor，shape与gradOutput相同，数据类型支持FLOAT16、BFLOAT16、FLOAT、FlOAT64、INT8、UINT8、INT16、INT32、INT64、BOOL、COMPLEX64、COMPLEX128。数据格式支持ND（参考），数据类型和且数据格式需要与self一致。
 * @param [out] workspaceSize: 返回用户需要在npu device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
aclnnStatus aclnnNLLLoss2dBackwardGetWorkspaceSize(const aclTensor *gradOutput, const aclTensor *self,
                                                   const aclTensor *target, const aclTensor *weight, int64_t reduction,
                                                   int64_t ignoreIndex, aclTensor *totalWeight,  aclTensor *out,
                                                   uint64_t *workspaceSize, aclOpExecutor **executor);

/**
 * @brief aclnnNLLLoss2dBackward的第二段接口，用于执行计算。
 *
 * 算子功能：完成加法计算
 * 计算公式：
 *
 * 实现说明：
 * api计算的基本路径：
 * ```mermaid
 * graph LR
 *  A[(self)] -->B([Contiguous]) -->D([Transpose]) -->E([Reshape]) -->  L([NLLLossGrad])
 *  F[(target)] -->G([Contiguous]) --> Q([Cast])-->H([Reshape]) -->  L([NLLLossGrad])
 *  C[(gradOutput)] -->X([Contiguous]) -->Y{reduction == 'none'}--是--->Z([Reshape]) -->  L([NLLLossGrad])
 *  Y{reduction == 'none'}--否---> L([NLLLossGrad])
 *  I[(weight)] --> J([Contiguous]) --> L([NLLLossGrad])
 *  K((reduction)) --> L([NLLLossGrad])
 *  U((ignoreIndex)) --> L([NLLLossGrad])
 *  M[(totalWeight)] -->  L([NLLLossGrad]) -->O([Reshape]) -->P([Transpose]) --> N[(out)]
 *  ```
 *
 * @param [in] workspace: 在npu device侧申请的workspace内存起址。
 * @param [in] workspace_size: 在npu device侧申请的workspace大小，由第一段接口aclnnAddGetWorkspaceSize获取。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @param [in] stream: acl stream流。
 * @return aclnnStatus: 返回状态码。
 */
aclnnStatus aclnnNLLLoss2dBackward(void* workspace, uint64_t workspaceSize, aclOpExecutor* executor,
                                   aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif  // OP_API_INC_NLL_LOSS2_DBACKWARD_H_
