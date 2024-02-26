/**
* @file aclnn.h
*
* Copyright (C) Huawei Technologies Co., Ltd. 2024. All Rights Reserved.
*
* This program is distributed in the hope that it will be useful,
* but WITHOUT ANY WARRANTY; without even the implied warranty of
* MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.
*/

#ifndef INC_EXTERNAL_ACL_ACLNN_H_
#define INC_EXTERNAL_ACL_ACLNN_H_

#include "acl_base.h"

#ifdef __cplusplus
extern "C" {
#endif
typedef int32_t aclnnStatus;

ACL_FUNC_VISIBILITY aclnnStatus aclnnFinalize();
#ifdef __cplusplus
}
#endif

#endif // INC_EXTERNAL_ACL_ACLNN_H_
