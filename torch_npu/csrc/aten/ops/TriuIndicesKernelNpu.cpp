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
at::Tensor &triu_indices_out_npu_nocheck(at::Tensor &result, int64_t row, int64_t col, int64_t offset) {
  OpCommand cmd;
  cmd.Name("TriuIndices")
      .Output(result)
      .Attr("row", row)
      .Attr("col", col)
      .Attr("offset", offset)
      .Attr("dtype", result.scalar_type())
      .Run();
  return result;
}

at::Tensor NPUNativeFunctions::triu_indices(
    int64_t row,
    int64_t col,
    int64_t offset,
    c10::optional<at::ScalarType> dtype_opt,
    c10::optional<at::Layout> layout_opt,
    c10::optional<at::Device> device_opt,
    c10::optional<bool> pin_memory_opt) {
  auto device = device_or_default(device_opt);
  at::TensorOptions option;
  option = option.dtype(dtype_opt)
                 .layout(layout_opt)
                 .device(device)
                 .pinned_memory(pin_memory_opt);
  TORCH_CHECK((row >= 0), "Input row should be not less than 0, but got ", row);
  TORCH_CHECK((col >= 0), "Input col should be not less than 0, but got ", col);
  // get the output size
  auto offset1 = offset - 1;
  auto m_first_row = offset1 > 0 ? std::min<int64_t>(col, 1 + offset1) : row + offset1 > 0;
  auto m_last_row = std::max<int64_t>(0, std::min<int64_t>(col, row + offset1));
  auto n_row_all = std::max<int64_t>(0, std::min<int64_t>(row, row + offset1));
  auto n_row_trapezoid = m_last_row - m_first_row + 1;
  auto tril_size = ((m_first_row + m_last_row) * n_row_trapezoid) >> 1;
  auto diff_row = n_row_all - n_row_trapezoid;
  if (diff_row > 0) {
    tril_size += diff_row * col;
  }
  auto triu_size = row * col - tril_size;
  c10::SmallVector<int64_t, N> outputSize = {2, triu_size};
  at::Tensor result = OpPreparation::ApplyTensorWithFormat(outputSize, option, ACL_FORMAT_ND);
  triu_indices_out_npu_nocheck(result, row, col, offset);
  return result;
}
} // namespace native
} // namespace at_npu
