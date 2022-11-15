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
at::Tensor& bessel_i0_out_npu_nocheck(const at::Tensor& x, at::Tensor& y) {
  OpCommand cmd;
  cmd.Name("BesselI0")
      .Input(x)
      .Output(y)
      .Run();

  return y;
}

at::Tensor& NPUNativeFunctions::i0_out(const at::Tensor& x, at::Tensor& y) {
  OpPreparation::CheckOut(
      {x},
      y,
      x);
  bessel_i0_out_npu_nocheck(x, y);

  return y;
}

at::Tensor NPUNativeFunctions::i0(const at::Tensor& x) {
  at::Tensor y = OpPreparation::ApplyTensor(x);
  bessel_i0_out_npu_nocheck(x, y);

  return y;
}

} // namespace native
} // namespace at_npu
