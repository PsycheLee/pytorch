// Copyright (c) 2020 Huawei Technologies Co., Ltd
// Copyright (c) 2019, Facebook CORPORATION.
// All rights reserved.
//
// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
#include "torch_npu/csrc/aten/NPUNativeOpApiFunctions.h"
#include "torch_npu/csrc/aten/ops/op_api/op_api_common.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu
{
  namespace native
  {
    int64_t get_reduce(c10::string_view reduce)
    {
        if (reduce == "add") {
            return 1;
        } else if (reduce == "multiply") {
            return 2;
        }
        return 0;
    }

    // scatter.src
    at::Tensor NPUNativeOpApiFunctions::scatter(const at::Tensor& self, int64_t dim, const at::Tensor& index,
        const at::Tensor& src) {
        DO_COMPATIBILITY(aclnnScatter, NPUNativeFunctions::scatter(self, dim, index, src));
        at::Tensor result = OpPreparation::ApplyTensor(self);
        OpPreparation::CheckOut({self, src, index}, result, self);
        int64_t reduction = 0;
        EXEC_NPU_CMD(aclnnScatter, self, dim, index, src, reduction, result);
        return result;
    }

    // scatter.reduce
    at::Tensor NPUNativeOpApiFunctions::scatter(const at::Tensor& self, int64_t dim, const at::Tensor& index,
        const at::Tensor& src, c10::string_view reduce) {
        DO_COMPATIBILITY(aclnnScatter, NPUNativeFunctions::scatter(self, dim, index, src, reduce));
        at::Tensor result = OpPreparation::ApplyTensor(self);
        OpPreparation::CheckOut({self, src, index}, result, self);
        int64_t reduction = get_reduce(reduce);
        EXEC_NPU_CMD(aclnnScatter, self, dim, index, src, reduction, result);
        return result;
    }

    // scatter.value
    at::Tensor NPUNativeOpApiFunctions::scatter(const at::Tensor& self, int64_t dim, const at::Tensor& index,
        const at::Scalar& value) {
        DO_COMPATIBILITY(aclnnScatterValue, NPUNativeFunctions::scatter(self, dim, index, value));
        at::Tensor result = OpPreparation::ApplyTensor(self);
        OpPreparation::CheckOut({self, index}, result, self);
        int64_t reduction = 0;
        EXEC_NPU_CMD(aclnnScatterValue, self, dim, index, value, reduction, result);
        return result;
    }

    // scatter.value_reduce
    at::Tensor NPUNativeOpApiFunctions::scatter(const at::Tensor& self, int64_t dim, const at::Tensor& index,
        const at::Scalar& value, c10::string_view reduce) {
        DO_COMPATIBILITY(aclnnScatterValue, NPUNativeFunctions::scatter(self, dim, index, value, reduce));
        at::Tensor result = OpPreparation::ApplyTensor(self);
        OpPreparation::CheckOut({self, index}, result, self);
        int64_t reduction = get_reduce(reduce);
        EXEC_NPU_CMD(aclnnScatterValue, self, dim, index, value, reduction, result);
        return result;
    }


    // scatter_.src
    at::Tensor& NPUNativeOpApiFunctions::scatter_(at::Tensor& self, int64_t dim, const at::Tensor& index, 
        const at::Tensor& src) {
        DO_COMPATIBILITY(aclnnInplaceScatter, NPUNativeFunctions::scatter_(self, dim, index, src));
        OpPreparation::CheckOut({self, src, index}, self, self);
        int64_t reduction = 0;
        EXEC_NPU_CMD(aclnnInplaceScatter, self, dim, index, src, reduction);
        return self;
    }

    // scatter_.reduce
    at::Tensor& NPUNativeOpApiFunctions::scatter_(at::Tensor& self, int64_t dim, const at::Tensor& index, 
        const at::Tensor& src, c10::string_view reduce) {
        DO_COMPATIBILITY(aclnnInplaceScatter, NPUNativeFunctions::scatter_(self, dim, index, src, reduce));
        OpPreparation::CheckOut({self, src, index}, self, self);
        int64_t reduction = get_reduce(reduce);
        EXEC_NPU_CMD(aclnnInplaceScatter, self, dim, index, src, reduction);
        return self;
    }

    // scatter_.value
    at::Tensor& NPUNativeOpApiFunctions::scatter_(at::Tensor& self, int64_t dim, const at::Tensor& index, 
        const at::Scalar& value) {
        DO_COMPATIBILITY(aclnnInplaceScatterValue, NPUNativeFunctions::scatter_(self, dim, index, value));
        OpPreparation::CheckOut({self, index}, self, self);
        int64_t reduction = 0;
        EXEC_NPU_CMD(aclnnInplaceScatterValue, self, dim, index, value, reduction);
        return self;
    }

    // scatter_.value_reduce
    at::Tensor& NPUNativeOpApiFunctions::scatter_(at::Tensor& self, int64_t dim, const at::Tensor& index,
        const at::Scalar& value, c10::string_view reduce) {
        DO_COMPATIBILITY(aclnnInplaceScatterValue, NPUNativeFunctions::scatter_(self, dim, index, value, reduce));
        OpPreparation::CheckOut({self, index}, self, self);
        int64_t reduction = get_reduce(reduce);
        EXEC_NPU_CMD(aclnnInplaceScatterValue, self, dim, index, value, reduction);
        return self;
    }


    // scatter.src_out
    at::Tensor& NPUNativeOpApiFunctions::scatter_out(const at::Tensor& self, int64_t dim, const at::Tensor& index, 
        const at::Tensor& src, at::Tensor& result) {
        DO_COMPATIBILITY(aclnnScatter, NPUNativeFunctions::scatter_out(self, dim, index, src, result));
        OpPreparation::CheckOut({self, src, index}, result, self);
        int64_t reduction = 0;
        EXEC_NPU_CMD(aclnnScatter, self, dim, index, src, reduction, result);
        return result;
    }

    // scatter.reduce_out
    at::Tensor& NPUNativeOpApiFunctions::scatter_out(const at::Tensor& self, int64_t dim, const at::Tensor& index, 
        const at::Tensor& src, c10::string_view reduce, at::Tensor& result) {
        DO_COMPATIBILITY(aclnnScatter, NPUNativeFunctions::scatter_out(self, dim, index, src, reduce, result));
        OpPreparation::CheckOut({self, src, index}, result, self);
        int64_t reduction = get_reduce(reduce);
        EXEC_NPU_CMD(aclnnScatter, self, dim, index, src, reduction, result);
        return result;
    }

    // scatter.value_out
    at::Tensor& NPUNativeOpApiFunctions::scatter_out(const at::Tensor& self, int64_t dim, const at::Tensor& index,
        const at::Scalar& value, at::Tensor& result) {
        DO_COMPATIBILITY(aclnnScatterValue, NPUNativeFunctions::scatter_out(self, dim, index, value, result));
        OpPreparation::CheckOut({self, index}, result, self);
        int64_t reduction = 0;
        EXEC_NPU_CMD(aclnnScatterValue, self, dim, index, value, reduction, result);
        return result;
    }

    // scatter.value_reduce_out
    at::Tensor& NPUNativeOpApiFunctions::scatter_out(const at::Tensor& self, int64_t dim, const at::Tensor& index,
        const at::Scalar& value, c10::string_view reduce, at::Tensor& result) {
        DO_COMPATIBILITY(aclnnScatterValue, NPUNativeFunctions::scatter_out(self, dim, index, value, reduce, result));
        OpPreparation::CheckOut({self, index}, result, self);
        int64_t reduction = get_reduce(reduce);
        EXEC_NPU_CMD(aclnnScatterValue, self, dim, index, value, reduction, result);
        return result;
    }
  } // namespace native
} // namespace at_npu
