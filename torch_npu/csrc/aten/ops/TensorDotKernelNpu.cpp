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
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu {
namespace native {

 

at::Tensor& tensordot_out_npu_nocheck(
    const at::Tensor& self, 
    const at::Tensor& other,
    at::IntArrayRef dims_self,
    at::IntArrayRef dims_other,
    at::Tensor& result) {
    
  OpCommand cmd;
  cmd.Name("TensorDot")
      .Input(self)
      .Input(other)
      .Output(result)
      .Attr("x1_indices", dims_self)
      .Attr("x2_indices", dims_other)
      .Run();

  return result;
}

at::Tensor& NPUNativeFunctions::tensordot_out(
    const at::Tensor& self, 
    const at::Tensor& other,
    at::IntArrayRef dims_self,
    at::IntArrayRef dims_other,
    at::Tensor& result) {
  OpPreparation::CheckOut(
    {self, other},
    result,
    self
  );
  tensordot_out_npu_nocheck(self, other, dims_self, dims_other, result);
}

at::Tensor NPUNativeFunctions::tensordot(
    const at::Tensor& self, 
    const at::Tensor& other,
    at::IntArrayRef dims_self,
    at::IntArrayRef dims_other) {
  at::Tensor result = OpPreparation::ApplyTensor(self);
  tensordot_out_npu_nocheck(self, other, dims_self, dims_other, result);
  return result;
}

}
}