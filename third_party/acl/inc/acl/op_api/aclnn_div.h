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
#ifndef OP_API_INC_DIV_H_
#define OP_API_INC_DIV_H_

#include "../acl_op_api.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief aclnnDiv的第一段接口，根据具体的计算流程，计算workspace大小。
 *
 * 算子功能：完成除法计算
 * 计算公式：
 * $$ out_i = \frac{input_i}{other_i} $$
 *
 * 实现说明：
 * api计算的基本路径：
 * ```mermaid
 * graph LR
 *     A[(Self)]  --> B([l0::Contiguous]) --> B1([l0::Cast])
 *     B1 -->C([l0::RealDiv])  
 *     E[(other)] --> F([l0::Contiguous]) --> F1([l0::Cast])
 *     F1 --> C  --> C1([l0::Cast])
 *     C1 --> I([l0::ViewCopy])
 *     I --> J[(out)]
 * ```
 *
 * @param [in] self: npu
 * device侧的aclTensor，数据类型支持整型，浮点类型，且数据类型需要与other构成互相推导关系，shape需要与other满足broadcast关系。
 * 支持非连续的Tensor，数据格式支持ND，且数据格式需要与other一致。
 * @param [in] other: npu
 * device侧的aclTensor，数据类型支持整型，浮点类型，且数据类型需要与self构成互相推导关系，shape需要与self满足broadcast关系。
 * 支持非连续的Tensor，数据格式支持ND，且数据格式需要与self一致。
 * @param [in] out: npu
 * device侧的aclTensor，数据类型支持整型，浮点类型，且数据类型需要是self与other推导之后可转换的数据类型，shape需要是self与other
 * broadcast之后的shape，数据格式支持ND，且数据格式需要与self一致。
 * @param [out] workspaceSize: 返回用户需要在npu device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
aclnnStatus aclnnDivGetWorkspaceSize(const aclTensor *self, const aclTensor *other, aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor);

/**
 * @brief aclnnDiv的第二段接口，用于执行计算。
 *
 * 算子功能：完成除法计算
 * 计算公式：
 * $$ out_i = \frac{input_i}{other_i} $$
 *
 * 实现说明：
 * api计算的基本路径：
 * ```mermaid
 * graph LR
 *     A[(Self)]  --> B([l0::Contiguous]) --> B1([l0::Cast])
 *     B1 -->C([l0::RealDiv])  
 *     E[(other)] --> F([l0::Contiguous]) --> F1([l0::Cast])
 *     F1 --> C  --> C1([l0::Cast])
 *     C1 --> I([l0::ViewCopy])
 *     I --> J[(out)]
 * ```
 *
 * @param [in] workspace: 在npu device侧申请的workspace内存起址。
 * @param [in] workspace_size: 在npu device侧申请的workspace大小，由第一段接口aclnnDivGetWorkspaceSize获取。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @param [in] stream: acl stream流。
 * @return aclnnStatus: 返回状态码。
 */
aclnnStatus aclnnDiv(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);

/**
 * @brief aclnnInplaceDiv的第一段接口，根据具体的计算流程，计算workspace大小。
 *
 * 算子功能：完成除法计算
 * 计算公式：
 * $$ out_i = \frac{input_i}{other_i} $$
 *
 * 实现说明：
 * api计算的基本路径：
 * ```mermaid
 * graph LR
 *     A[(Self)]  --> B([l0::Contiguous]) --> B1([l0::Cast])
 *     B1 -->C([l0::RealDiv])  
 *     E[(other)] --> F([l0::Contiguous]) --> F1([l0::Cast])
 *     F1 --> C  --> C1([l0::Cast])
 *     C1 --> I([l0::ViewCopy])
 *     I --> J[(out)]
 * ```
 *
 * @param [in] self: npu
 * device侧的aclTensor，数据类型支持整型，浮点类型，且数据类型需要与other构成互相推导关系，shape需要与other满足broadcast关系。
 * 支持非连续的Tensor，数据格式支持ND，且数据格式需要与other一致。
 * @param [in] other: npu
 * device侧的aclTensor，数据类型支持整型，浮点类型，且数据类型需要与self构成互相推导关系，shape需要与self满足broadcast关系。
 * 支持非连续的Tensor，数据格式支持ND，且数据格式需要与self一致。
 * @param [in] out: npu
 * device侧的aclTensor，数据类型支持整型，浮点类型，且数据类型需要是self与other推导之后可转换的数据类型，shape需要是self与other
 * broadcast之后的shape，数据格式支持ND，且数据格式需要与self一致。
 * @param [out] workspaceSize: 返回用户需要在npu device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
aclnnStatus aclnnInplaceDivGetWorkspaceSize(const aclTensor *self, const aclTensor *other, uint64_t *workspaceSize, aclOpExecutor **executor);

/**
 * @brief aclnnInplaceDiv的第二段接口，用于执行计算。
 *
 * 算子功能：完成除法计算
 * 计算公式：
 * $$ out_i = \frac{input_i}{other_i} $$
 *
 * 实现说明：
 * api计算的基本路径：
 * ```mermaid
 * graph LR
 *     A[(Self)]  --> B([l0::Contiguous]) --> B1([l0::Cast])
 *     B1 -->C([l0::RealDiv])  
 *     E[(other)] --> F([l0::Contiguous]) --> F1([l0::Cast])
 *     F1 --> C  --> C1([l0::Cast])
 *     C1 --> I([l0::ViewCopy])
 *     I --> J[(out)]
 * ```
 *
 * @param [in] workspace: 在npu device侧申请的workspace内存起址。
 * @param [in] workspace_size: 在npu device侧申请的workspace大小，由第一段接口aclnnDivGetWorkspaceSize获取。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @param [in] stream: acl stream流。
 * @return aclnnStatus: 返回状态码。
 */
aclnnStatus aclnnInplaceDiv(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);

/**
 * @brief aclnnInplaceDivMod的第一段接口，根据具体的计算流程，计算workspace大小。
 *
 * 算子功能：完成除法计算，并对小数部分进行处理
 * 计算公式：
 * $$ out_i = \frac{input_i}{other_i} $$
 *
 * 实现说明：
 * api计算的基本路径：
 * 计算图一：
 * 场景：当roundingMode 值为2时，对self、other调用FloorDiv算子完成计算。
 * ```mermaid
 * graph LR
 *     A[(Self)]  --> B([l0::Contiguous]) --> B1([l0::Cast])
 *     B1 -->C([l0::FloorDiv])
 *     
 *     E[(other)] --> F([l0::Contiguous]) --> F1([l0::Cast])
 *     F1 --> C  --> C1([l0::Cast])
 *     C1 --> I([l0::ViewCopy])
 *     I --> J[(out)]
 * ```
 * 
 * 计算图二：
 * 场景：当roundingMode 值为1时，先对self、other调用RealDiv算子完成计算，再调Trunc算子进行余数舍入处理。
 * 
 * ```mermaid
 * graph LR
 *     A[(Self)]  --> B([l0::Contiguous]) --> B1([l0::Cast])
 *     B1 -->C([l0::RealDiv])
 *     
 *     E[(other)] --> F([l0::Contiguous]) --> F1([l0::Cast])
 *     F1 --> C --> K([l0::Trunc]) --> K2([l0::Cast]) --> I2([l0::ViewCopy])--> J1[(out)]
 * ```
 * 
 * 计算图三：
 * 场景：当roundingMode 值为0时，对self、other调用RealDiv算子完成计算。
 * 
 * ```mermaid
 * graph LR
 *     A[(Self)]  --> B([l0::Contiguous]) --> B1([l0::Cast])
 *     B1 -->C([l0::RealDiv])
 *     
 *     E[(other)] --> F([l0::Contiguous]) --> F1([l0::Cast])
 *     F1 --> C  --> C1([l0::Cast])
 *     C1 --> I([l0::ViewCopy])
 *     I --> J[(out)]
 * ```
 *
 * @param [in] self: npu
 * device侧的aclTensor，数据类型支持整型，浮点类型，且数据类型需要与other构成互相推导关系，shape需要与other满足broadcast关系。
 * 支持非连续的Tensor，数据格式支持ND，且数据格式需要与other一致。
 * @param [in] other: npu
 * device侧的aclTensor，数据类型支持整型，浮点类型，且数据类型需要与self构成互相推导关系，shape需要与self满足broadcast关系。
 * 支持非连续的Tensor，数据格式支持ND，且数据格式需要与self一致。
 * @param [in] roundingMode：余数处理方式的整型常量，枚举值如下：0-默认不执行舍入。1-将除法的小数部分舍入为零。2-向下舍入除法的结果。
 * @param [in] out: npu
 * device侧的aclTensor，数据类型支持整型，浮点类型，且数据类型需要是self与other推导之后可转换的数据类型，shape需要是self与other
 * broadcast之后的shape，数据格式支持ND，且数据格式需要与self一致。
 * @param [out] workspaceSize: 返回用户需要在npu device侧申请的workspace大小。
 * @param [out] executor: 返回op执行器，包含算子计算流程。
 * @return aclnnStatus: 返回状态码。
 */
aclnnStatus aclnnDivModGetWorkspaceSize(const aclTensor *self, const aclTensor *other, int roundingMode, const aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor);

/**
 * @brief aclnnInplaceDivMod的第二段接口，用于执行计算。
 *
 * 算子功能：完成除法计算，并对小数部分进行处理
 * 计算公式：
 * $$ out_i = \frac{input_i}{other_i} $$
 *
 * 实现说明：
 * api计算的基本路径：
 * 计算图一：
 * 场景：当roundingMode 值为2时，对self、other调用FloorDiv算子完成计算。
 * ```mermaid
 * graph LR
 *     A[(Self)]  --> B([l0::Contiguous]) --> B1([l0::Cast])
 *     B1 -->C([l0::FloorDiv])
 *     
 *     E[(other)] --> F([l0::Contiguous]) --> F1([l0::Cast])
 *     F1 --> C  --> C1([l0::Cast])
 *     C1 --> I([l0::ViewCopy])
 *     I --> J[(out)]
 * ```
 * 
 * 计算图二：
 * 场景：当roundingMode 值为1时，先对self、other调用RealDiv算子完成计算，再调Trunc算子进行余数舍入处理。
 * 
 * ```mermaid
 * graph LR
 *     A[(Self)]  --> B([l0::Contiguous]) --> B1([l0::Cast])
 *     B1 -->C([l0::RealDiv])
 *     
 *     E[(other)] --> F([l0::Contiguous]) --> F1([l0::Cast])
 *     F1 --> C  --> K([l0::Trunc]) --> K2([l0::Cast]) --> I2([l0::ViewCopy])--> J1[(out)]
 * ```
 * 
 * 计算图三：
 * 场景：当roundingMode 值为0时，对self、other调用RealDiv算子完成计算。
 * 
 * ```mermaid
 * graph LR
 *     A[(Self)]  --> B([l0::Contiguous]) --> B1([l0::Cast])
 *     B1 -->C([l0::RealDiv])
 *     
 *     E[(other)] --> F([l0::Contiguous]) --> F1([l0::Cast])
 *     F1 --> C  --> C1([l0::Cast])
 *     C1 --> I([l0::ViewCopy])
 *     I --> J[(out)]
 * ```
 *
 * @param [in] workspace: 在npu device侧申请的workspace内存起址。
 * @param [in] workspace_size: 在npu device侧申请的workspace大小，由第一段接口aclnnDivGetWorkspaceSize获取。
 * @param [in] executor: op执行器，包含了算子计算流程。
 * @param [in] stream: acl stream流。
 * @return aclnnStatus: 返回状态码。
 */
aclnnStatus aclnnDivMod(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);

aclnnStatus aclnnDivsGetWorkspaceSize(const aclTensor *self, const aclTensor *other, aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnDivModsGetWorkspaceSize(const aclTensor *self, const aclTensor *other, int roundingMode, const aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnDivs(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);

aclnnStatus aclnnDivMods(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif  // OP_API_INC_DIV_H_
