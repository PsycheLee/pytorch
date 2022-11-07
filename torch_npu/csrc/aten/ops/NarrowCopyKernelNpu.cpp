// Copyright (c) 2022, Huawei Technologies.All rights reserved.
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
namespace at_npu{
namespace native {

 at::Tensor& narrow_copy_out_npu_nocheck(
     at::Tensor& result,
     const at::Tensor& self,
     int64_t dim,
     int64_t start,
     int64_t length) {
  int64_t dim_len = self.dim();

  TORCH_CHECK(dim_len > 0, "narrow() cannot be applied to a 0-dim tensor.");

  int64_t min = -dim_len;
  int64_t max = dim_len - 1;
 
  TORCH_CHECK(dim>=min&&dim<=max, "Dimension out of range (expected to be in range)");     
  
  if (dim < 0) {
    dim += dim_len;
  }

  auto cur_size = self.size(dim);
  if (start != cur_size) {  // start being the end is valid, but not a valid dim specification.
    start = c10::maybe_wrap_dim(start, cur_size);
  }
  TORCH_CHECK(length >= 0 && start <= cur_size - length,
      "start (", start, ") + length (", length, ") exceeds dimension size (", cur_size, ").");
   
  const int SIZE = 8;
  const int N=32;
  
  c10::SmallVector<int64_t, SIZE> outputSize;
  outputSize = input_same_output_size(self);
  outputSize[dim] = length;

  result = OpPreparation::ApplyTensor(self, outputSize);

  c10::SmallVector<int64_t, N> offsetList(self.dim(), 0);
  offsetList[dim] = start;

  c10::SmallVector<int64_t, N> sizeList(self.dim(), -1);
  sizeList[dim] = length;

  OpCommand cmd;
  cmd.Name("StridedSlice")
      .Input(self)
      .Input(offsetList)
      .Input(sizeList)
      .Output(result)
      .Run();
  return result;
}
 at::Tensor NPUNativeFunctions::narrow_copy(
     const at::Tensor& self,
     int64_t dim,
     int64_t start,
     int64_t length){
    at::Tensor result=OpPreparation::ApplyTensor(self);
    narrow_copy_out_npu_nocheck(result,self,dim,start,length);
    return result.clone(at::MemoryFormat::Contiguous);
}

 at::Tensor& NPUNativeFunctions::narrow_copy_out(
     const at::Tensor& self,
     int64_t dim,
     int64_t start,
     int64_t length,
     at::Tensor& result){
    OpPreparation::CheckOut(
        {self},
        result,
        self);
    narrow_copy_out_npu_nocheck(result,self,dim,start,length);
    return result;
}

} // namespace native
} // namespace at