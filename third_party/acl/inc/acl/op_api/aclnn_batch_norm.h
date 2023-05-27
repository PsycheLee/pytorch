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
#ifndef OP_API_INC_BATCH_NORM_H_
#define OP_API_INC_BATCH_NORM_H_

#include "../acl_op_api.h"

namespace op {
const aclTensor *ResizeFrom1D(const aclTensor *cdim, const aclTensor *input, bool training, aclOpExecutor *executor);

const aclTensor *ResizeTo1D(const aclTensor *result, const aclTensor *output, aclOpExecutor *executor);

const aclTensor *ResizeFromND(const aclTensor *input, aclOpExecutor *executor);

const aclTensor *ResizeToND(const aclTensor *output, const aclTensor *input, aclOpExecutor *executor);

const aclTensor *ResizeFrom5D(const aclTensor *input, aclOpExecutor *executor);

const aclTensor *ResizeTo5D(const aclTensor *output, const aclTensor *input, aclOpExecutor *executor);

aclTensor *FillScalar(int64_t dim, int value, aclOpExecutor *executor);
}  // namespace op

#ifdef __cplusplus
extern "C" {
#endif

aclnnStatus aclnnBatchNormGetWorkspaceSize(const aclTensor *input, const aclTensor *weight, const aclTensor *bias,
                                           aclTensor *runningMean, aclTensor *runningVar, bool training,
                                           float momentum, float eps, aclTensor *output, aclTensor *saveMean,
                                           aclTensor *saveInvstd, uint64_t *workspaceSize, aclOpExecutor **executor);

aclnnStatus aclnnBatchNorm(void *workspace, uint64_t workspaceSize, aclOpExecutor *executor, const aclrtStream stream);

#ifdef __cplusplus
}
#endif

#endif  // OP_API_INC_BATCH_NORM_H_
