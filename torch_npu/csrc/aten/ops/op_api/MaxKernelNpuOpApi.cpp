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
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/aten/NPUNativeOpApiFunctions.h"
#include "torch_npu/csrc/aten/ops/op_api/op_api_common.h"

namespace at_npu {
namespace native {

at::Tensor& NPUNativeOpApiFunctions::maximum_out(const at::Tensor& self, const at::Tensor& other, at::Tensor& result) {
  DO_COMPATIBILITY(aclnnMaximum, NPUNativeFunctions::maximum_out(self, other, result));
  auto outputSize = broadcast_ops_npu_output_size(self, other);
  OpPreparation::CheckOut({self, other}, result, result, outputSize);
  EXEC_NPU_CMD(aclnnMaximum, self, other, result);
  return result;
}

at::Tensor NPUNativeOpApiFunctions::maximum(const at::Tensor& self, const at::Tensor& other) {
  DO_COMPATIBILITY(aclnnMaximum, NPUNativeFunctions::maximum(self, other));
  auto outputSize = broadcast_ops_npu_output_size(self, other);
  at::ScalarType high_type = at::native::result_type(self, other);
  at::Tensor result = OpPreparation::ApplyTensor(outputSize, self.options().dtype(high_type), self);
  EXEC_NPU_CMD(aclnnMaximum, self, other, result);
  return result;
}

tuple<at::Tensor&, at::Tensor&> NPUNativeOpApiFunctions::max_out(
    const at::Tensor& self,
    int64_t dim,
    bool keepdim,
    at::Tensor& output,
    at::Tensor& indices) {
  if (!output.is_contiguous() || !indices.is_contiguous()) {
      auto out = NPUNativeFunctions::max(self, dim, keepdim);
      output.copy_(std::get<0>(out));
      indices.copy_(std::get<1>(out));
      return std::tie(output, indices);
  }

  at::SmallVector<int64_t, SIZE> dims = {dim};
  auto outputSize = reduce_ops_npu_output_size(self, dims, keepdim);
  at::SmallVector<int64_t, SIZE> indicesSize = outputSize;

  OpPreparation::CheckOut(
      {self},
      output,
      CalcuOpUtil::GetTensorNpuFormat(self),
      self.scalar_type(),
      outputSize);
  OpPreparation::CheckOut(
      {self},
      indices,
      ACL_FORMAT_ND,
      at::ScalarType::Long,
      outputSize);
  auto func = [&self, dim, keepdim](at::Tensor& output, at::Tensor& indices) {
    EXEC_NPU_CMD(aclnnMaxDim, self, dim, keepdim, output, indices);
  };

  at::Tensor indices_tmp;
  OpPipeWithMultiOut<at::Tensor&, at::Tensor&> pipe(output, indices_tmp);
  return pipe.FixOutputSizeAndFormat<0>({self}, self, ACL_FORMAT_ND, outputSize)
            .ApplyOutputWithSpecailParams<1>(
                indicesSize, 
                self.options().dtype(at::ScalarType::Int), 
                ACL_FORMAT_ND)
            .Call(func)
            .ReflushOutputDtype<1>(at::ScalarType::Long)
            .FixOutputExceptDtype<1>({self}, ACL_FORMAT_ND, at::ScalarType::Long, indicesSize)
            .FixOutputWithReplace<1>(indices)
            .ReturnRef<at::Tensor&, at::Tensor&>();
}

tuple<at::Tensor, at::Tensor> NPUNativeOpApiFunctions::max(
    const at::Tensor& self, 
    int64_t dim, 
    bool keepdim) {
  at::Tensor selfCast = self;
  if(self.dtype() == at::ScalarType::Bool || self.dtype() == at::ScalarType::Int){
    selfCast = NPUNativeFunctions::npu_dtype_cast(self, at::ScalarType::Float);
  }
  at::SmallVector<int64_t, SIZE> dims = {dim};
  auto outputSize = reduce_ops_npu_output_size(selfCast, dims, keepdim);
  at::SmallVector<int64_t, SIZE> indicesSize = outputSize;
  auto func = [&selfCast, dim, keepdim](at::Tensor outputs, at::Tensor indices) {
    EXEC_NPU_CMD(aclnnMaxDim, selfCast, dim, keepdim, outputs, indices);
  };

  at::Tensor outputs, indices;
  OpPipeWithDefinedMultiOut<at::Tensor, at::Tensor> pipe(outputs, indices);
  std::tie(outputs, indices) = pipe.ApplyOutputWithSpecailParams<0>(outputSize, selfCast.options(), ACL_FORMAT_ND)
      .ApplyOutputWithSpecailParams<1>(indicesSize, selfCast.options().dtype(at::ScalarType::Int), ACL_FORMAT_ND) // use default format
      .Call(func)
      .ReflushOutputDtype<1>(at::ScalarType::Long)
      .Return<at::Tensor, at::Tensor>();
  if(self.dtype() == at::ScalarType::Bool || self.dtype() == at::ScalarType::Int){
    outputs = outputs.to(self.dtype());
  }
  return std::tie(outputs, indices);
}

}  // namespace native
}  // namespace at_npu
