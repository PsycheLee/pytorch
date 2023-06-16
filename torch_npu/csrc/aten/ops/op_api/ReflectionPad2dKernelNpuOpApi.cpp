// Copyright (c) 2023 Huawei Technologies Co., Ltd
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

#include "torch_npu/csrc/aten/ops/op_api/op_api_common.h"

#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/aten/NPUNativeOpApiFunctions.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu {
namespace native {

static c10::SmallVector<int64_t, SIZE> reflection_pad2d_npu_output_size(const at::Tensor& self, at::IntArrayRef padding) {
  int64_t padding_num = padding.size();
  int64_t self_num = self.dim();
  TORCH_CHECK(padding_num == 4, "padding length should be 4");
  TORCH_CHECK(self_num == 3 || self_num == 4, "self should be 3D or 4D");
  // -3, -2, -1, 0, 1, 2, 3 are indexes
  int64_t padding_l = padding[0];
  int64_t padding_r = padding[1];
  int64_t padding_t = padding[2];
  int64_t padding_b = padding[3];
  int64_t C = self.size(-3);
  int64_t H = self.size(-2);
  int64_t W = self.size(-1);
  int64_t Ho = H + padding_t + padding_b;
  int64_t Wo = W + padding_l + padding_r;
  c10::SmallVector<int64_t, SIZE> output_size = {C, Ho, Wo};
  // 4 is dim
  if (self_num == 4) {
    // -4 is index
    int64_t N = self.size(-4);
    output_size = {N, C, Ho, Wo};
  }
  return output_size;
}

at::Tensor& NPUNativeOpApiFunctions::reflection_pad2d_out(const at::Tensor& self, at::IntArrayRef padding,
                                                          at::Tensor& out) {
  DO_COMPATIBILITY(aclnnReflectionPad2d,
                   NPUNativeFunctions::reflection_pad2d_out(self, padding, out));

  auto output_size = reflection_pad2d_npu_output_size(self, padding);
  OpPreparation::CheckOut({self}, out, self, output_size);
  EXEC_NPU_CMD(aclnnReflectionPad2d, self, padding, out);
  return out;
}

at::Tensor NPUNativeOpApiFunctions::reflection_pad2d(const at::Tensor& self, at::IntArrayRef padding) {

  DO_COMPATIBILITY(aclnnReflectionPad2d,
                   NPUNativeFunctions::reflection_pad2d(self, padding));

  auto output_size = reflection_pad2d_npu_output_size(self, padding);
  at::Tensor out = OpPreparation::ApplyTensor(self, output_size);
  EXEC_NPU_CMD(aclnnReflectionPad2d, self, padding, out);
  return out;
}

}  // namespace native
}  // namespace at_npu
