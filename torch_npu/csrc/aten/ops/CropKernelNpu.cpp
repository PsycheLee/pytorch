// Copyright (c) 2022 Huawei Technologies Co., Ltd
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

at::Tensor &crop_nocheck(const at::Tensor &self, const at::Tensor &size,
                         int64_t axis, at::IntArrayRef offsets, at::Tensor &y) {
  auto images_dims = self.dim();
  TORCH_CHECK(
      images_dims >= 2,
      "the dims of images can only be greater than or equal to 2, but got: ",
      images_dims);

  auto size_dims = size.dim();
  TORCH_CHECK(size_dims == images_dims,
              "the dims of size must be equal to the dims of images, the dims "
              "of images is ",
              images_dims, " but the dims of size is : ", size_dims);

  TORCH_CHECK(axis == -2,
              "the value of axis must be equal to -2, but got: ", axis);

  TORCH_CHECK(offsets.size() == 2,
              "expected offsets_size equals to 2, but got size ",
              offsets.size());
  TORCH_CHECK((offsets[0] >= 0) && (offsets[1] >= 0),
              "the data value of offsets must be positive number, but "
              "got: ",
              offsets[0], " , ", offsets[1]);

  OpCommand cmd;
  cmd.Name("Crop")
      .Input(self)
      .Input(size)
      .Output(y)
      .Attr("axis", axis)
      .Attr("offsets", offsets)
      .Run();

  return y;
}

at::Tensor NPUNativeFunctions::npu_crop(const at::Tensor &self,
                                        const at::Tensor &size, int64_t axis,
                                        at::IntArrayRef offsets) {
  c10::SmallVector<int64_t, SIZE> output_size;
  auto self_dims = self.dim();
  for (int i = 0; i < self_dims - 2; ++i) {
    output_size.push_back(self.size(i));
  }
  output_size.push_back(offsets[0]);
  output_size.push_back(offsets[1]);
  at::Tensor result = OpPreparation::ApplyTensor(self, output_size);
  crop_nocheck(self, size, axis, offsets, result);
  return result;
}

}  // namespace native
}  // namespace at_npu
