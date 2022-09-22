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

#include "torch_npu/csrc/core/npu/register/OptionsManager.h"
#include "torch_npu/csrc/framework/FormatHelper.h"
#include "torch_npu/csrc/framework/StorageDescHelper.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu {
namespace native {

at::Tensor& NPUNativeFunctions::bmm_out(const at::Tensor& self, const at::Tensor& mat2, at::Tensor& result) {
  at::Tensor contiguousResult = result.is_contiguous() ? result : result.contiguous();
  auto isNdOut = (FormatHelper::GetFormat(result) == ACL_FORMAT_ND);

  at::Tensor contiguousSelf = self;
  at::Tensor contiguousMat2 = mat2;
  bool isSelfT = CalcuOpUtil::is_transpose_last_two_dims(self);
  bool isMat2T = CalcuOpUtil::is_transpose_last_two_dims(mat2);
  c10::SmallVector<int64_t, 3> permX1 = {0, 1, 2};
  c10::SmallVector<int64_t, 3> permX2 = {0, 1, 2};
  c10::SmallVector<int64_t, 3> permY = {0, 1, 2};
  bool reshapeSelf = false;
  bool reshapeMat2 = false;
  bool isSelfFlexTranspose = CalcuOpUtil::is_supported_by_transpose_batch_matmul(self, isNdOut, permX1, reshapeSelf);
  bool isMat2FlexTranspose = CalcuOpUtil::is_supported_by_transpose_batch_matmul(mat2, isNdOut, permX2, reshapeMat2);

  if (!isSelfT && !isSelfFlexTranspose) {
    contiguousSelf = NpuUtils::format_contiguous_add_copy_optimize(self);
  } else if (reshapeSelf) {
    auto reversePermX1 = CalcuOpUtil::reverse_permute({0, 1, 2}, permX1);
    at::Tensor tempTransposeTensor = contiguousSelf.permute(reversePermX1);
    StorageDescHelper::SetDesc(
        contiguousSelf,
        tempTransposeTensor.sizes(),
        tempTransposeTensor.strides());
  }
  if (!isMat2T && !isMat2FlexTranspose) {
    contiguousMat2 = NpuUtils::format_contiguous_add_copy_optimize(mat2);
  } else if (reshapeMat2) {
    auto reversePermX2 = CalcuOpUtil::reverse_permute({0, 1, 2}, permX2);
    at::Tensor tempTransposeTensor = contiguousMat2.permute(reversePermX2);
    StorageDescHelper::SetDesc(
        contiguousMat2,
        tempTransposeTensor.sizes(),
        tempTransposeTensor.strides());
  }

  // executing the NPU operator
  OpCommand cmd;
  if (isSelfFlexTranspose || isMat2FlexTranspose) {
    if (isSelfT) {
      permX1 = {0, 2, 1};
    }
    if (isMat2T) {
      permX2 = {0, 2, 1};
    }
    cmd.Name("TransposeBatchMatMul")
        .InputWithoutContiguous(contiguousSelf)
        .InputWithoutContiguous(contiguousMat2)
        .Output(contiguousResult)
        .Attr("perm_x1", permX1)
        .Attr("perm_x2", permX2)
        .Attr("perm_y", permY)
        .Run();
  } else {
    cmd.Name("BatchMatMul")
        .InputWithoutContiguous(contiguousSelf)
        .InputWithoutContiguous(contiguousMat2)
        .Output(contiguousResult)
        .Attr("adj_x1", isSelfT)
        .Attr("adj_x2", isMat2T)
        .Run();
  }

  if (!result.is_contiguous()) {
    result.copy_(contiguousResult);
  }
  return result;
}

at::Tensor NPUNativeFunctions::bmm(const at::Tensor& self, const at::Tensor& mat2) {
  // calculate the output size
  auto outputSize = {self.size(0), self.size(1), mat2.size(2)};

  // construct the output tensor of the NPU
  at::Tensor result;
  const auto &options = self.options();

  // 检查是否指定mm输出为NCHW。待NLP模型总体策略制定后删去
  if ((self.scalar_type() == at::ScalarType::Half)) {
    // check is 16-algined with high-performance
    auto isAligin = [&]() {
      return (!(static_cast<uint64_t>(self.size(1)) & 0x0000000F)) &&
             (!(static_cast<uint64_t>(self.size(2)) & 0x0000000F)) &&
             (!(static_cast<uint64_t>(mat2.size(1)) & 0x0000000F)) &&
             (!(static_cast<uint64_t>(mat2.size(2)) & 0x0000000F));
    };
    static auto mm_bmm_nd = env::CheckMmBmmNDEnable();
    // There is a data trampling problem in non-aligned scenes. For the time being, only aligned scenes are supported.
    if (FormatHelper::IsBaseFormatType(self) && FormatHelper::IsBaseFormatType(mat2) && 
        mm_bmm_nd && isAligin()) {
      result = NPUNativeFunctions::empty_with_format(
          outputSize, optTypeMetaToScalarType(options.dtype_opt()), options.layout_opt(),
          options.device_opt(), options.pinned_memory_opt(), ACL_FORMAT_ND);
    } else {
      result = NPUNativeFunctions::empty_with_format(
          outputSize, optTypeMetaToScalarType(options.dtype_opt()), options.layout_opt(),
          options.device_opt(), options.pinned_memory_opt(), ACL_FORMAT_FRACTAL_NZ);
    }
  } else {
    result = NPUNativeFunctions::empty_with_format(
        outputSize, optTypeMetaToScalarType(options.dtype_opt()), options.layout_opt(),
        options.device_opt(), options.pinned_memory_opt(), ACL_FORMAT_ND);
  }

  // calculate the output result of the NPU
  NPUNativeFunctions::bmm_out(self, mat2, result);

  return result;
}

at::Tensor NPUNativeFunctions::_bmm(const at::Tensor& self, const at::Tensor& mat2, bool deterministic) {
  return NPUNativeFunctions::bmm(self, mat2);
}

at::Tensor& NPUNativeFunctions::_bmm_out(const at::Tensor& self, const at::Tensor& mat2, bool deterministic, at::Tensor& result) {
  return NPUNativeFunctions::bmm_out(self, mat2, result);
}

} // namespace native
} // namespace at
