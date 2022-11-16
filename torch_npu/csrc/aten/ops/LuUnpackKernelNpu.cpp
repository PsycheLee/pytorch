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

namespace at_npu {
namespace native {

static inline void lu_unpack_check(
    const at::Tensor& LU_data,
    const at::Tensor& LU_pivots,
    bool unpack_data,
    bool unpack_pivots) {
  TORCH_CHECK(
      LU_data.dim() >= 2,
      "The dimension of LU_data must be equal to or larger tahn 2 but got a tensor with sizes ",
      LU_data.sizes());
  TORCH_CHECK(
      LU_pivots.size(LU_pivots.sizes().size() - 1) == std::min(LU_data.size(LU_data.sizes().size() - 1), LU_data.size(LU_data.sizes().size() - 2)),
      "The size of LU_pivots's last dimension should be equal to the minimum value of the last two dimensions of LU_data, "
      "but got the size of LU_pivots's last dimension ",
      LU_pivots.size(LU_pivots.sizes().size() - 1),
      "the minimum value of the last two dimensions of LU_data ",
      std::min(LU_data.size(LU_data.sizes().size() - 1), LU_data.size(LU_data.sizes().size() - 2)));
  for (int i = 0; i < LU_pivots.sizes().size() - 1; i++) {
    TORCH_CHECK(
        LU_pivots.size(i) == LU_data.size(i),
        "The batch dimension of LU_pivots and LU_pivots must be same");
  } 
}

std::tuple<at::Tensor, at::Tensor, at::Tensor> NPUNativeFunctions::npu_lu_unpack(
    const at::Tensor& LU_data,
    const at::Tensor& LU_pivots,
    bool unpack_data,
    bool unpack_pivots) {
  lu_unpack_check(LU_data, LU_pivots, unpack_data, unpack_pivots);
  // apply output tensor
  at::Tensor pivots = OpPreparation::ApplyTensor(LU_pivots);
  at::Tensor L = OpPreparation::ApplyTensor(LU_data);
  at::Tensor U = OpPreparation::ApplyTensor(LU_data);

  OpCommand cmd;
  cmd.Name("LuUnpack")
      .Input(LU_data)
      .Input(LU_pivots)
      .Output(pivots)
      .Output(L)
      .Output(U)
      .Attr("unpack_data", unpack_data)
      .Attr("unpack_pivots", unpack_pivots)
      .Run();
  return std::tie(pivots, L, U);
}
} // namespace native
} // namespace at_npu
