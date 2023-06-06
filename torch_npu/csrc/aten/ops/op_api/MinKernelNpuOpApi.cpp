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

#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/aten/NPUNativeOpApiFunctions.h"
#include "torch_npu/csrc/aten/ops/op_api/op_api_common.h"

namespace at_npu {
namespace native {

tuple<at::Tensor&, at::Tensor&> NPUNativeOpApiFunctions::min_out(
    const at::Tensor& self,
    int64_t dim,
    bool keepdim,
    at::Tensor& output,
    at::Tensor& indices) {
  c10::SmallVector<int64_t, SIZE> dims = {dim};
  auto outputSize = reduce_ops_npu_output_size(self, dims, keepdim);
  c10::SmallVector<int64_t, SIZE> indicesSize = outputSize;
  auto func = [&self, dim, keepdim](at::Tensor& output, at::Tensor& indices) {
    EXEC_NPU_CMD(aclnnMinDim, self, dim, keepdim, output, indices);
  };

  at::Tensor indices_tmp;
  OpPipeWithMultiOut<at::Tensor&, at::Tensor&> pipe(output, indices_tmp);
  return pipe.FixOutputSizeAndFormat<0>({self}, self, ACL_FORMAT_ND, outputSize)
            .ApplyOutputWithSpecailParams<1>(indicesSize, self.options().dtype(at::ScalarType::Int), ACL_FORMAT_ND)
            .Call(func)
            .ReflushOutputDtype<1>(at::ScalarType::Long)
            .FixOutputExceptDtype<1>({self}, ACL_FORMAT_ND, at::ScalarType::Long, indicesSize)
            .FixOutputWithReplace<1>(indices)
            .ReturnRef<at::Tensor&, at::Tensor&>();
}

tuple<at::Tensor, at::Tensor> NPUNativeOpApiFunctions::min(const at::Tensor& self, int64_t dim, bool keepdim) {
  at::Tensor selfCast = self;
  if(self.dtype() == at::ScalarType::Bool){
    selfCast = NPUNativeFunctions::npu_dtype_cast(self, at::ScalarType::Float);
  }
  c10::SmallVector<int64_t, SIZE> dims = {dim};
  auto outputSize = reduce_ops_npu_output_size(selfCast, dims, keepdim);
  c10::SmallVector<int64_t, SIZE> indicesSize = outputSize;
  auto func = [&selfCast, dim, keepdim](at::Tensor outputs, at::Tensor indices) {
    EXEC_NPU_CMD(aclnnMinDim, selfCast, dim, keepdim, outputs, indices);
  };

  at::Tensor outputs, indices;
  OpPipeWithDefinedMultiOut<at::Tensor, at::Tensor> pipe(outputs, indices);
  std::tie(outputs, indices) = pipe.ApplyOutputWithSpecailParams<0>(outputSize, selfCast.options(), ACL_FORMAT_ND)
      .ApplyOutputWithSpecailParams<1>(indicesSize, selfCast.options().dtype(at::ScalarType::Int), ACL_FORMAT_NCHW)
      .Call(func)
      .ReflushOutputDtype<1>(at::ScalarType::Long)
      .Return<at::Tensor, at::Tensor>();

  if(self.dtype() == at::ScalarType::Bool){
    outputs = NPUNativeFunctions::npu_dtype_cast(outputs, at::ScalarType::Bool);
  }
  return std::tie(outputs, indices);
}

} // namespace native
} // namespace at_npu
