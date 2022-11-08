// Copyright (c) 2020, Huawei Technologies.All rights reserved.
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

namespace at_npu {
namespace native {

tuple<at::Tensor&, at::Tensor&> amax_out_npu_nocheck(
    const at::Tensor& self,
    int64_t dim,
    bool keepdim,
    at::Tensor& output,
    at::Tensor& indices) {
  OpCommand cmd;
  cmd.Name("ArgMaxWithValue")
      .Input(self)
      .Output(indices)
      .Output(output)
      .Attr("dimension", dim)
      .Attr("keep_dims", keepdim)
      .Run();
  return std::tie(output, indices);
}

at::Tensor& amax_out_npu_nocheck(
    const at::Tensor& self,
    at::IntArrayRef dims,
    bool keepdim,
    at::Tensor& result) {
  OpCommand cmd;
  cmd.Name("ReduceMax")
      .Input(self)
      .Input(dims)
      .Output(result)
      .Attr("keep_dims", keepdim)
      .Run();
    return result;
}

tuple<at::Tensor&, at::Tensor&> amin_out_npu_nocheck(
    const at::Tensor& self,
    int64_t dim,
    bool keepdim,
    at::Tensor& output,
    at::Tensor& indices) {
  OpCommand cmd;
  cmd.Name("ArgMinWithValue")
      .Input(self)
      .Output(indices)      
      .Output(output)
      .Attr("dimension", dim)
      .Attr("keep_dims", keepdim)
      .Run();
  return std::tie(output, indices);
}

at::Tensor& amin_out_npu_nocheck(
    const at::Tensor& self,
    at::IntArrayRef dims,
    bool keepdim,
    at::Tensor& result) {
  OpCommand cmd;
  cmd.Name("ReduceMin")
    .Input(self)
    .Input(dims)
    .Output(result)
    .Attr("keep_dims", keepdim)
    .Run();
  return result;
}

at::Tensor calmin(const at::Tensor& self, int64_t dim, bool keepdim) {
  at::Tensor selfCast = self;
  if(self.dtype() == at::ScalarType::Bool){
    selfCast = self.to(at::ScalarType::Float);
  }
  c10::SmallVector<int64_t, SIZE> dims = {dim};
  auto outputSize = reduce_ops_npu_output_size(selfCast, dims, keepdim);
  c10::SmallVector<int64_t, SIZE> indicesSize = outputSize;
  auto func = [&selfCast, dim, keepdim](at::Tensor outputs, at::Tensor indices) {
    amin_out_npu_nocheck(selfCast, dim, keepdim, outputs, indices);
  };

  at::Tensor outputs, indices;
  OpPipeWithDefinedMultiOut<at::Tensor, at::Tensor> pipe(outputs, indices);
  std::tie(outputs, indices) = pipe.ApplyOutputWithSpecailParams<0>(outputSize, selfCast.options(), ACL_FORMAT_ND)
      .ApplyOutputWithSpecailParams<1>(indicesSize, selfCast.options().dtype(at::ScalarType::Int), ACL_FORMAT_NCHW)
      .Call(func)
      .ReflushOutputDtype<1>(at::ScalarType::Long)
      .Return<at::Tensor, at::Tensor>();

  if(self.dtype() == at::ScalarType::Bool){
    outputs = outputs.to(at::ScalarType::Bool);
  }
  return outputs;
}

at::Tensor calmax(
    const at::Tensor& self, 
    int64_t dim, 
    bool keepdim) {
  at::Tensor selfCast = self;
  if(self.dtype() == at::ScalarType::Bool || self.dtype() == at::ScalarType::Int){
    selfCast = self.to(at::ScalarType::Float);
  }
  at::SmallVector<int64_t, SIZE> dims = {dim};
  auto outputSize = reduce_ops_npu_output_size(selfCast, dims, keepdim);
  at::SmallVector<int64_t, SIZE> indicesSize = outputSize;
  auto func = [&selfCast, dim, keepdim](at::Tensor outputs, at::Tensor indices) {
    amax_out_npu_nocheck(selfCast, dim, keepdim, outputs, indices);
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
  return outputs;
}

at::Tensor get_max(
    const at::Tensor& self, 
    at::IntArrayRef dims, 
    bool keepdim) {
  auto outputSize = reduce_ops_npu_output_size(self, dims, keepdim);
  int64_t npu_format = CalcuOpUtil::get_tensor_npu_format(self);
  if (outputSize.empty()) {
    npu_format = ACL_FORMAT_ND;
  }
  at::Tensor result = OpPreparation::ApplyTensorWithFormat(self, outputSize, npu_format);
  amax_out_npu_nocheck(self, dims, keepdim, result);
  return result;
}

at::Tensor calmax(const at::Tensor& self) {
	at::SmallVector<int64_t, SIZE> dims = CalcuOpUtil::get_dimlist_for_tensor(self);
	return get_max(self, dims, false);
}

at::Tensor get_min(
    const at::Tensor& self, 
    at::IntArrayRef dims, 
    bool keepdim) {
  auto outputSize = reduce_ops_npu_output_size(self, dims, keepdim);
  int64_t npu_format = CalcuOpUtil::get_tensor_npu_format(self);
  if (outputSize.empty()) {
    npu_format = ACL_FORMAT_ND;
  }
  at::Tensor result = OpPreparation::ApplyTensorWithFormat(self, outputSize, npu_format);
  amin_out_npu_nocheck(self, dims, keepdim, result);
  return result;
}

at::Tensor calmin(const at::Tensor& self) {
	at::SmallVector<int64_t, SIZE> dims = CalcuOpUtil::get_dimlist_for_tensor(self);
	return get_min(self, dims, false);
}

std::tuple<at::Tensor, at::Tensor> NPUNativeFunctions::_aminmax(const at::Tensor &self) {
	at::Tensor a = calmin(self);
	at::Tensor b = calmax(self);
	return std::tie(a, b);
}

std::tuple<at::Tensor, at::Tensor> NPUNativeFunctions::_aminmax(const at::Tensor &self, int64_t dim, bool keepdim) {
	at::Tensor a = calmin(self, dim, keepdim);
	at::Tensor b = calmax(self, dim, keepdim);
	return std::tie(a, b);
}

} // namespace native
} // namespace at_npu/
