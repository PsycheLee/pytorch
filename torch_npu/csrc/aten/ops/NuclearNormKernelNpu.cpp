// Copyright (c) 2020 Huawei Technologies Co., Ltd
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

#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"

namespace at_npu {
namespace native {

at::Tensor &nuclear_norm_out_npu_nocheck(at::Tensor &out,
                                         const at::Tensor &self,
                                         at::IntArrayRef dim, bool keepdim) {
  OpCommand cmd;
  cmd.Name("NuclearNorm")
      .Input(self)
      .Output(out)
      .Attr("dim", dim)
      .Attr("keepdim", keepdim)
      .Run();

  return out;
}

// nuclear_norm
at::Tensor NPUNativeFunctions::nuclear_norm(const at::Tensor &self,
                                            bool keepdim) {
  at::IntArrayRef dim = {0, 1};
  auto outputSize = reduce_ops_npu_output_size(self, dim, keepdim);
  at::Tensor result = OpPreparation::ApplyTensor(self, outputSize);
  nuclear_norm_out_npu_nocheck(result, self, dim, keepdim);
  return result;
}

// nuclear_norm.out
at::Tensor &NPUNativeFunctions::nuclear_norm_out(const at::Tensor &self,
                                                 bool keepdim,
                                                 at::Tensor &out) {
  at::IntArrayRef dim = {0, 1};
  auto outputSize = reduce_ops_npu_output_size(self, dim, keepdim);
  OpPreparation::CheckOut({self}, out, ACL_FORMAT_ND, self.scalar_type(),
                          outputSize);
  nuclear_norm_out_npu_nocheck(out, self, dim, keepdim);
  return out;
}

// nuclear_norm.dim
at::Tensor NPUNativeFunctions::nuclear_norm(const at::Tensor &self,
                                                at::IntArrayRef dim,
                                                bool keepdim) {
  auto outputSize = reduce_ops_npu_output_size(self, dim, keepdim);
  at::Tensor result = OpPreparation::ApplyTensor(self, outputSize);
  nuclear_norm_out_npu_nocheck(result, self, dim, keepdim);
  return result;
}

// nuclear_norm.dim_out
at::Tensor &NPUNativeFunctions::nuclear_norm_out(const at::Tensor &self,
                                                     at::IntArrayRef dim,
                                                     bool keepdim,
                                                     at::Tensor &out) {
  auto outputSize = reduce_ops_npu_output_size(self, dim, keepdim);
  OpPreparation::CheckOut({self}, out, ACL_FORMAT_ND, self.scalar_type(),
                          outputSize);
  nuclear_norm_out_npu_nocheck(out, self, dim, keepdim);
  return out;
}

} // namespace native
} // namespace at_npu
