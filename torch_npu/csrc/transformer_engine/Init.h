#pragma once

#include <ATen/ATen.h>
#ifndef BUILD_LIBTORCH
#include <torch/csrc/python_headers.h>
#endif
#include "torch_npu/csrc/core/npu/NPUMacros.h"
#include "torch_npu/csrc/core/npu/NPUException.h"
#include "torch_npu/csrc/framework/utils/OpPreparation.h"
#include "third_party/acl/inc/acl/acl_base.h"

namespace torch_npu {
namespace te {
const int g_teToAclOffset = 256;

#define TE_ENUM_OFFSET(new_name, old_name) new_name = static_cast<int>(old_name) + g_teToAclOffset,

#ifndef BUILD_LIBTORCH
TORCH_NPU_API PyMethodDef* te_functions();
#endif

enum class DType {
    TE_DT_UNDEFINED = -1,
    TE_ENUM_OFFSET(TE_FLOAT, ACL_FLOAT)
    TE_ENUM_OFFSET(TE_FLOAT16, ACL_FLOAT16)
    TE_ENUM_OFFSET(TE_INT8, ACL_INT8)
    TE_ENUM_OFFSET(TE_INT32, ACL_INT32)
    TE_ENUM_OFFSET(TE_UINT8, ACL_UINT8)
    TE_ENUM_OFFSET(TE_INT16, ACL_INT16)
    TE_ENUM_OFFSET(TE_UINT16, ACL_UINT16)
    TE_ENUM_OFFSET(TE_UINT32, ACL_UINT32)
    TE_ENUM_OFFSET(TE_INT64, ACL_INT64)
    TE_ENUM_OFFSET(TE_UINT64, ACL_UINT64)
    TE_ENUM_OFFSET(TE_DOUBLE, ACL_DOUBLE)
    TE_ENUM_OFFSET(TE_BOOL, ACL_BOOL)
    TE_ENUM_OFFSET(TE_STRING, ACL_STRING)
    TE_ENUM_OFFSET(TE_COMPLEX64, ACL_COMPLEX64)
    TE_ENUM_OFFSET(TE_COMPLEX128, ACL_COMPLEX128)
    TE_ENUM_OFFSET(TE_BF16, ACL_BF16)
    TE_ENUM_OFFSET(TE_INT4, ACL_INT4)
    TE_ENUM_OFFSET(TE_UINT1, ACL_UINT1)
    TE_ENUM_OFFSET(TE_COMPLEX32, ACL_COMPLEX32)
    TE_ENUM_OFFSET(TE_HIFLOAT8, ACL_HIFLOAT8)
    TE_ENUM_OFFSET(TE_FLOAT8_E5M2, ACL_FLOAT8_E5M2)
    TE_ENUM_OFFSET(TE_FLOAT8_E4M3FN, ACL_FLOAT8_E4M3FN)
    TE_ENUM_OFFSET(TE_FLOAT8_E8M0, ACL_FLOAT8_E8M0)
    TE_ENUM_OFFSET(TE_FLOAT6_E3M2, ACL_FLOAT6_E3M2)
    TE_ENUM_OFFSET(TE_FLOAT6_E2M3, ACL_FLOAT6_E2M3)
    TE_ENUM_OFFSET(TE_FLOAT4_E2M1, ACL_FLOAT4_E2M1)
    TE_ENUM_OFFSET(TE_FLOAT4_E1M2, ACL_FLOAT4_E1M2)
};

inline bool IsTEDType(int64_t t)
{
    if (t >= g_teToAclOffset) {
        return true;
    }
    return false;
}

// Both torch_npu::te::DType and ScalarType are supported
inline aclDataType GetAclDataType(int64_t t)
{
    if (t >= g_teToAclOffset) {
        return static_cast<aclDataType>(t - g_teToAclOffset);
    }
    return at_npu::native::OpPreparation::convert_to_acl_data_type(
        static_cast<at::ScalarType>(t));
}

inline aclDataType GetAclDataType(DType t)
{
    return static_cast<aclDataType>(static_cast<int32_t>(t) - g_teToAclOffset);
}

inline at::ScalarType GetATenDType(int64_t t)
{
    aclDataType aclType = GetAclDataType(t);
    return at_npu::native::OpPreparation::convert_to_scalar_type(aclType);
}

const std::string TeDataTypeToString(int64_t dType);

} // namespace te
} // namespace torch_npu
