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
#ifndef OP_API_INC_ADDMV_H_
#define OP_API_INC_ADDMV_H_

#include "../acl_op_api.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnAddmv的第一段接口，根据具体的计算流程，计算workspace大小。
 *
 * 功能描述：完成矩阵乘向量然后加向量的计算
 * 
 * 计算公式：
 * 
 * $$
 * out = β * self + α * (mat @ vec)
 * $$
 * 
 * 参数描述：
 * 
 * @param [in]   self            |  输入tensor：npu device侧的aclTensor，数据类型支持整型，浮点数据类型，且数据类型需要与mat和vec的乘积构成互相推导关系，shape需要与mat和
                                    vec的乘积满足broadcast关系。支持非连续的Tensor，数据格式支持ND，且数据格式需要与mat和vec的乘积一致。
 * @param [in]   mat             |  和vec进行乘法运算的Tensor：npu device侧的aclTensor，数据类型支持整型，浮点数据类型，且数据类型需要与self构成互相推导关系，shape需要与
                                    self满足broadcast关系。支持非连续的Tensor，数据格式支持ND，<br>且数据格式需要与self一致。
 * @param [in]   vec             |  和mat进行乘法运算的Tensor：npu device侧的aclTensor，数据类型支持整型，浮点数据类型，且数据类型需要与self构成互相推导关系，shape需要与
                                    self满足broadcast关系。支持非连续的Tensor，数据格式支持ND，<br>且数据格式需要与self一致。
 * @param [in]   alpha           |  mat和vec乘积的系数，默认为1：host侧的aclScalar，数据类型需要可转换成self与other推导后的数据类型。
 * @param [in]   out             |  指定的输出tensor：npu device侧的aclTensor，数据类型支持整型，浮点数据类型，且数据类型需要是self与other推导之后可转换的数据类型（参考说
                                    明），shape需要是self与other broadcast之后的shape，数据格式支持ND，且数据格式需要与self一致。
 * @param [in]   beta            |  self的系数，默认为1：host侧的aclScalar，数据类型需要可转换成self与other推导后的数据类型。
 * @param [out]  workspace_size  |  返回用户需要在npu device侧申请的workspace大小。
 * @param [out]  executor        |  返回op执行器，包含了算子计算流程。
 * @return       aclnnStatus     |  返回状态码  
 */
aclnnStatus aclnnAddmvGetWorkspaceSize(const aclTensor *self, const aclTensor *mat, const aclTensor *vec, const aclScalar *alpha,
                                       const aclScalar *beta, aclTensor *out, int8_t cubeMathType, uint64_t *workspace_size, aclOpExecutor **executor);                                    
/**
 * @brief aclnnAddmv的第二段接口，用于执行计算。
 *
 * 算子功能：完成矩阵乘向量然后加向量的计算
 * 计算公式：
 * out = β * self + α * (mat @ vec)
 *
 * 实现说明：
 * api计算的基本路径：
```mermaid
graph LR
	A[(Self)] -->B([Contiguous])
    B --> C([Cast])
    C -->D([Add])
    E[(Mat)] -->F([Contiguous])
    F --> G([Cast])
    G-->L([Mul])
    L --> H([MatMul])
    H -->U([Squeeze])
    U-->D
    I[(Vec)]-->J([Contiguous])
    J --> K([Cast])
    K-->T([Unsqueeze])
    T-->H
    M[(Apha)]--> N([Cast])
    N-->L
    O[(Beta)]--> P([Cast])
    P-->D
    D --> Q([Cast])
    Q --> R([ViewCopy])
    R --> S[(Out)]
```
 *
 * @param [in] workspace: 在npu device侧申请的workspace内存起址。
 * @param [in] workspace_size: 在npu device侧申请的workspace大小，由第一段接口aclnnAddGetWorkspaceSize获取。
 * @param [in] stream: acl stream流。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
aclnnStatus aclnnAddmv(void *workspace, uint64_t workspace_size, aclOpExecutor *executor, aclrtStream stream);

/**
 * @brief aclnnInplaceAddmv的第一段接口，根据具体的计算流程，计算workspace大小。
 *
 * 功能描述：完成矩阵乘向量然后加向量的计算
 * 
 * 计算公式：
 * 
 * $$
 * out = β * self + α * (mat @ vec)
 * $$
 * 
 * 参数描述：
 * 
 * @param [in]   self            |  输入tensor：npu device侧的aclTensor，数据类型支持整型，浮点数据类型，且数据类型需要与mat和vec的乘积构成互相推导关系，shape需要与mat和
                                    vec的乘积满足broadcast关系。支持非连续的Tensor，数据格式支持ND，且数据格式需要与mat和vec的乘积一致。
 * @param [in]   mat             |  和vec进行乘法运算的Tensor：npu device侧的aclTensor，数据类型支持整型，浮点数据类型，且数据类型需要与self构成互相推导关系，shape需要与
                                    self满足broadcast关系。支持非连续的Tensor，数据格式支持ND，<br>且数据格式需要与self一致。
 * @param [in]   vec             |  和mat进行乘法运算的Tensor：npu device侧的aclTensor，数据类型支持整型，浮点数据类型，且数据类型需要与self构成互相推导关系，shape需要与
                                    self满足broadcast关系。支持非连续的Tensor，数据格式支持ND，<br>且数据格式需要与self一致。
 * @param [in]   alpha           |  mat和vec乘积的系数，默认为1：host侧的aclScalar，数据类型需要可转换成self与other推导后的数据类型。
 * @param [in]   beta            |  self的系数，默认为1：host侧的aclScalar，数据类型需要可转换成self与other推导后的数据类型。
 * @param [out]  workspace_size  |  返回用户需要在npu device侧申请的workspace大小。
 * @param [out]  executor        |  返回op执行器，包含了算子计算流程。
 * @return       aclnnStatus     |  返回状态码  
 */
aclnnStatus aclnnInplaceAddmvGetWorkspaceSize(const aclTensor *self, const aclTensor *mat, const aclTensor *vec, const aclScalar *alpha,
                                              const aclScalar *beta, int8_t cubeMathType, uint64_t *workspace_size, aclOpExecutor **executor);

/**
 * @brief aclnnInplaceAddmv的第二段接口，用于执行计算。
 *
 * 算子功能：完成矩阵乘向量然后加向量的计算
 * 计算公式：
 * out = β * self + α * (mat @ vec)
 *
 * 实现说明：
 * api计算的基本路径：
```mermaid
graph LR
	A[(Self)] -->B([Contiguous])
    B --> C([Cast])
    C -->D([Add])
    E[(Mat)] -->F([Contiguous])
    F --> G([Cast])
    G-->L([Mul])
    L --> H([MatMul])
    H -->U([Squeeze])
    U-->D
    I[(Vec)]-->J([Contiguous])
    J --> K([Cast])
    K-->T([Unsqueeze])
    T-->H
    M[(Apha)]--> N([Cast])
    N-->L
    O[(Beta)]--> P([Cast])
    P-->D
    D --> Q([Cast])
    Q --> R([ViewCopy])
    R --> S[(Out)]
```
 *
 * @param [in] workspace: 在npu device侧申请的workspace内存起址。
 * @param [in] workspace_size: 在npu device侧申请的workspace大小，由第一段接口aclnnAddGetWorkspaceSize获取。
 * @param [in] stream: acl stream流。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
aclnnStatus aclnnInplaceAddmv(void *workspace, uint64_t workspace_size, aclOpExecutor *executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif  // OP_API_INC_ADD_H_
