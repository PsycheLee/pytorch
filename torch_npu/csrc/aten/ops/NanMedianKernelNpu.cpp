// Copyright (c) 2022 Huawei Technologies Co., Ltd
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

namespace at_npu {
namespace native {

c10::SmallVector<int64_t, SIZE> nanmedian_npu_output_size(
    const at::Tensor& self,
    int64_t dim,
    bool keepdim) {
  dim = CalcuOpUtil::MakeWrapDim(dim, self.dim());
  at::IntArrayRef dims(dim);
  return reduce_ops_npu_output_size(self, dims, keepdim);
}

at::Tensor& nanmedian_out_nocheck(
    at::Tensor& result,
    const at::Tensor& self) {
  OpCommand cmd;
  cmd.Name("Median")
      .Input(self)
      .Output(result)
      .Attr("global_median", true)
      .Attr("axis", (int64_t)0)
      .Attr("keepdim", false)
      .Attr("ignore_nan", true)
      .Run();

  return result;
}

std::tuple<at::Tensor&, at::Tensor&> nanmedian_out_value_nocheck(
    at::Tensor& values,
    at::Tensor& indices,
    const at::Tensor& self,
    int64_t dim,
    bool keepdim) {
  
  OpCommand cmd;
  cmd.Name("Median")
      .Input(self)
      .Output(values)
      .Output(indices)
      .Attr("global_median", false)
      .Attr("axis", dim)
      .Attr("keepdim", keepdim)
      .Attr("ignore_nan", true)
      .Run();

  return tuple<at::Tensor&, at::Tensor&>(values, indices);
}

std::tuple<at::Tensor&, at::Tensor&> NPUNativeFunctions::nanmedian_out(
    const at::Tensor& self,
    int64_t dim,
    bool keepdim,
    at::Tensor& values,
    at::Tensor& indices) {
  auto outputSize = nanmedian_npu_output_size(self, dim, keepdim);
  OpPreparation::CheckOut(
      {self},
      values,
      ACL_FORMAT_ND,
      self.scalar_type(),
      outputSize);

  OpPreparation::CheckOut(
      {self},
      indices,
      ACL_FORMAT_ND,
      at::ScalarType::Long,
      outputSize);

  nanmedian_out_value_nocheck(values, indices, self, dim, keepdim);
  return tuple<at::Tensor&, at::Tensor&>(values, indices);
}

std::tuple<at::Tensor&, at::Tensor&> NPUNativeFunctions::nanmedian_out(
    const at::Tensor& self,
    at::Dimname dim,
    bool keepdim,
    at::Tensor& values,
    at::Tensor& indices) {
    return NPUNativeFunctions::nanmedian_out(self, dim, keepdim, values, indices);
}

at::Tensor NPUNativeFunctions::nanmedian(const at::Tensor& self) {
  at::Tensor result = OpPreparation::ApplyTensorWithFormat(
      {}, self.options(), CalcuOpUtil::GetTensorNpuFormat(self));

  nanmedian_out_nocheck(result, self);
  return result;
}

std::tuple<at::Tensor, at::Tensor> NPUNativeFunctions::nanmedian(
    const at::Tensor& self,
    int64_t dim,
    bool keepdim) {
  auto outputSize = nanmedian_npu_output_size(self, dim, keepdim);
  at::Tensor values = OpPreparation::ApplyTensor(self, outputSize);
  //NCHW -> reflush base format
  at::Tensor indices = OpPreparation::ApplyTensorWithFormat(
      outputSize, self.options().dtype(at::kLong), ACL_FORMAT_NCHW);

  nanmedian_out_value_nocheck(values, indices, self, dim, keepdim);
  return tuple<at::Tensor&, at::Tensor&>(values, indices);
}

std::tuple<at::Tensor, at::Tensor> NPUNativeFunctions::nanmedian(
    const at::Tensor& self,
    at::Dimname dim,
    bool keepdim) {
  return NPUNativeFunctions::nanmedian(self, dimname_to_position(self, dim), keepdim);
}

} // namespace native
} // namespace at_npu
