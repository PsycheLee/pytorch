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
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu {
namespace native {

tuple<at::Tensor&, at::Tensor&> NPUNativeFunctions::adaptive_max_pool2d_out(
    const at::Tensor& self,
    at::IntArrayRef output_size,
    at::Tensor& output,
    at::Tensor& indices) {
  OpPreparation::CheckMemory({self}, {output, indices});
  auto inputsize = self.sizes();
  c10::SmallVector<int64_t, N> input_size;
  if (inputsize.size() == 3) {
    c10::SmallVector<int64_t, N> size = {inputsize[1], inputsize[2]};
    input_size = at::IntArrayRef(size);
  } else if (inputsize.size() == 4) {
    c10::SmallVector<int64_t, N> size = {inputsize[2], inputsize[3]};
    input_size = at::IntArrayRef(size);
  }

  // H and W can not be divided, temporarily reported error processing
  TORCH_CHECK((input_size[0] % output_size[0] == 0 && input_size[1] % output_size[1] == 0),
      "H and W must be divisible");

  OpCommand cmd;
  cmd.Name("AdaptiveMaxPool2d")
      .Input(self, "x", ACL_FORMAT_NCHW)
      .Output(output, "y", ACL_FORMAT_NCHW)
      .Output(indices, "argmax", ACL_FORMAT_NCHW, "int32")
      .Attr("output_size", output_size)
      .Run();
  
  return tuple<at::Tensor&, at::Tensor&>(output, indices);
}

tuple<at::Tensor, at::Tensor> NPUNativeFunctions::adaptive_max_pool2d(
    const at::Tensor& self,
    at::IntArrayRef output_size) {
  for (int64_t i = 0; i < self.dim(); i++) {
    TORCH_CHECK(
        self.size(i) > 0,
        "adaptive_max_pooling2d(): expected input to have non-empty spatial dimensions, "
        "but input has sizes ",
        self.sizes(),
        " with dimension ",
        i,
        " being "
        "empty");
  }
  TORCH_CHECK(
      (self.dim() == 3 || self.dim() == 4),
      "non-empty 3D or 4D (batch mode) tensor expected for input");
  TORCH_CHECK(
      (output_size.size() == 2),
      "adaptive_max_pool2d: internal error: output_size.size() must be 2");
  int64_t n = self.size(0);
  int64_t c = self.size(1);
  int64_t h = self.size(2);
  int64_t w = self.size(3);
  int64_t stride_h = h / output_size[0];
  int64_t stride_w = w / output_size[1];
  int64_t kernel_size_h = h - (output_size[0] - 1) * stride_h;
  int64_t kernel_size_w = w - (output_size[1] - 1) * stride_w;
  int64_t output_h = output_size[0];
  int64_t output_w = output_size[1];
  c10::SmallVector<int64_t, SIZE> output_sizes = {n, c, output_h, output_w};
  const int64_t BLOCKSIZE = 16;
  int64_t mask_h = kernel_size_h * kernel_size_w;
  int64_t mask_w = (CeilDiv(output_h * output_w, BLOCKSIZE) + 1);
  c10::SmallVector<int64_t, SIZE> indices_size = {n, c, mask_h, mask_w};
  at::Tensor output = OpPreparation::ApplyTensor(self, output_sizes);
  at::Tensor indices =
      OpPreparation::ApplyTensorWithFormat(indices_size, self.options().dtype(at::kShort), ACL_FORMAT_NC1HWC0);

  NPUNativeFunctions::adaptive_max_pool2d_out(self, output_size, output, indices);
  return tuple<at::Tensor, at::Tensor>(output, indices);
}


} // namespace native
} // namespace at_npu
