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

namespace at_npu {
namespace native {

int64_t calc_shape_prod(const at::Tensor& self, at::IntArrayRef dim) {
  int64_t shape_prod = 1;
  if (self.dim() == 0) {
    shape_prod = 1;
  } else if (dim.size() == 0) {
    for (auto i = 0; i < self.dim(); i++) {
      shape_prod *= self.size(i);
    }
  } else {
    for(auto i = 0; i < dim.size(); i++) {
      shape_prod *= self.size(dim[i]);
    }
  }
  return shape_prod;
}

tuple<at::Tensor&, at::Tensor&> std_mean_out_npu_nocheck(
    at::Tensor& resultStd,
    at::Tensor& resultMean,
    const at::Tensor& self,
    at::IntArrayRef dim,
    bool unbiased,
    bool keepdim) {
  OpCommand cmd1;
  cmd1.Name("ReduceMeanD")
      .Input(self)
      .Output(resultMean)
      .Attr("axes", dim)
      .Attr("keep_dims", keepdim)
      .Run();

  auto shape_prod = calc_shape_prod(self, dim);
  if (shape_prod == 1 && shape_prod <= correction) {
    result_std.fill_(NAN);
    return std::tie(result_std, result_mean);
  }
  if (correction > 1 && shape_prod <= correction) {
    result_std.fill_(INFINITY);
    return std::tie(result_std, result_mean);
  }

  at::Tensor resultMeanCopy = resultMean;
  if (resultMean.dim() != 0 && keepdim == false) {
    auto dimVector = array_to_small_vector(dim);
    std::sort(dimVector.begin(), dimVector.end());
    for (int64_t i = 0; i < dimVector.size(); i++) {
      resultMeanCopy = resultMeanCopy.unsqueeze(dimVector[i]);
    }
  }
  resultMeanCopy = resultMeanCopy.expand(self.sizes());
  OpCommand cmd2;
  cmd2.Name("ReduceStdWithMean")
      .Input(self)
      .Input(resultMeanCopy)
      .Output(resultStd)
      .Attr("dim", dim)
      .Attr("unbiased", unbiased)
      .Attr("keepdim", keepdim)
      .Run();

  return std::tie(resultStd, resultMean);
}

at::Tensor& NPUNativeFunctions::std_out(
    const at::Tensor& self,
    at::IntArrayRef dim,
    bool unbiased,
    bool keepdim,
    at::Tensor& result) {
  auto outputSize = reduce_ops_npu_output_size(self, dim, keepdim);
  at::Tensor meanResult = OpPreparation::ApplyTensor(self, outputSize);

  OpPreparation::CheckOut(
      {self},
      result,
      ACL_FORMAT_ND,
      self.scalar_type(),
      outputSize);

  std_mean_out_npu_nocheck(result, meanResult, self, dim, unbiased, keepdim);

  return result;
}

at::Tensor& NPUNativeFunctions::std_out(
    const at::Tensor& self,
    at::DimnameList dim,
    bool unbiased,
    bool keepdim,
    at::Tensor& result) {
  return NPUNativeFunctions::std_out(self, dimnames_to_positions(self, dim), unbiased, keepdim, result);
}

at::Tensor NPUNativeFunctions::std(
    const at::Tensor & self,
    at::IntArrayRef dim,
    bool unbiased,
    bool keepdim) {
  auto outputSize = reduce_ops_npu_output_size(self, dim, keepdim);

  at::Tensor result1 = OpPreparation::ApplyTensor(self, outputSize);
  at::Tensor result2 = OpPreparation::ApplyTensor(self, outputSize);

  std_mean_out_npu_nocheck(result1, result2, self, dim, unbiased, keepdim);
  return result1;
}

at::Tensor NPUNativeFunctions::std(
    const at::Tensor & self,
    bool unbiased) {
  c10::SmallVector<int64_t, SIZE> dims = CalcuOpUtil::GetDimlistForTensor(self);
  return NPUNativeFunctions::std(self, dims, unbiased, false);
}

tuple <at::Tensor, at::Tensor> NPUNativeFunctions::std_mean(
    const at::Tensor & self,
    at::IntArrayRef dim,
    bool unbiased,
    bool keepdim) {
  auto outputSize = reduce_ops_npu_output_size(self, dim, keepdim);

  at::Tensor result1 = OpPreparation::ApplyTensor(self, outputSize);
  at::Tensor result2 = OpPreparation::ApplyTensor(self, outputSize);

  std_mean_out_npu_nocheck(result1, result2, self, dim, unbiased, keepdim);

  return std::tie(result1, result2);
}

tuple <at::Tensor, at::Tensor> NPUNativeFunctions::std_mean(
    const at::Tensor & self,
    bool unbiased) {
  c10::SmallVector<int64_t, SIZE> dims = CalcuOpUtil::GetDimlistForTensor(self);
  return NPUNativeFunctions::std_mean(self, dims, unbiased, false);
}

tuple <at::Tensor, at::Tensor> NPUNativeFunctions::std_mean(
    const at::Tensor & self,
    at::DimnameList dim,
    bool unbiased,
    bool keepdim) {
  return NPUNativeFunctions::std_mean(self, dimnames_to_positions(self, dim), unbiased, keepdim);
}

at::Tensor NPUNativeFunctions::std(
    const at::Tensor & self,
    at::DimnameList dim,
    bool unbiased,
    bool keepdim) {
  return NPUNativeFunctions::std(self, dimnames_to_positions(self, dim), unbiased, keepdim);
}
} // namespace native
} // namespace at_npu