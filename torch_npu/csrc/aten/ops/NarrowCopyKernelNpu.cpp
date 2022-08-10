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

namespace at_npu {
namespace native {

at::Tensor& narrow_copy_npu_nocheck(
    at::Tensor& result,
    const at::Tensor& self,
    int64_t dim,
    int64_t start,
    int64_t length){
 OpCommand cmd;
 cmd.Name("NarrowCopy")
      .Input(self)
      .Output(result)
      .Attr("dim", dim)
      .Attr("start", start)
      .Attr("length", length)
      .Run();
  return result;
}

at::Tensor at_npu::native::NPUNativeFunctions::narrow_copy(at::Tensor& result,const at::Tensor& self,int64_t dim,int64_t start,int64_t length){
  at::Tensor result = OpPreparation::ApplyTensor(self);
  narrow_copy_npu_nocheck(result,self,dim,start,length);
  return result;
}

static at::Tensor& at_npu::native::NPUNativeFunctions::narrow_copy_out(at::Tensor& result,const at::Tensor& self,int64_t dim,int64_t start,int64_t length){
OpPreparation::CheckOut(
    {self},
    result,
    self);
  narrow_copy_npu_nocheck(result,self,dim,start,length);
  return result;
}

} // namespace native
} // namespace at_npu