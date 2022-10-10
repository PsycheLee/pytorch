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

#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/framework/utils/AdvancedIndex.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu {
namespace native {

at::Tensor& index_put_nocheck(
    const at::Tensor& self,
    const at::Tensor& value,
    at::IntArrayRef indexed_sizes,
    at::IntArrayRef indexed_strides,
    const at::TensorList& indices,
    bool accumulate,
    at::Tensor& result) {
  OpCommand cmd;
  cmd.Name("IndexPutV2")
      .Input(self)
      .Input(value)
      .Input(indexed_sizes)
      .Input(indexed_strides);
  for (int i = 0; i < indices.size(); i++) {
    std::string name = "indices" + std::to_string(i);
    cmd.Input(indices[i], name);
  }
  cmd.Attr("accumulate", accumulate)
      .Output(result)
      .Run();
  return result;
}

at::Tensor NPUNativeFunctions::index_put(
    const at::Tensor& self,
    const c10::List<c10::optional<at::Tensor>> & indices,
    const at::Tensor& value,
    bool accumulate) {
  return self.clone(at::MemoryFormat::Contiguous).index_put_(indices, value, accumulate);
}

at::Tensor& NPUNativeFunctions::index_put_(
    at::Tensor& self,
    const c10::List<c10::optional<at::Tensor>> & indices,
    const at::Tensor& value,
    const bool accumulate) {
  return at::_index_put_impl_(self, indices, value, accumulate, false);
}

at::Tensor& NPUNativeFunctions::_index_put_impl_(
    at::Tensor& self,
    const c10::List<c10::optional<at::Tensor>> & orig,
    const at::Tensor& value,
    const bool accumulate,
    const bool unsafe) {
  at::Tensor selfCast = self;
  at::Tensor valueCast = value;
  if (accumulate && self.dtype() == at::kHalf) {
    selfCast = NPUNativeFunctions::npu_dtype_cast(self, at::kFloat);
    valueCast = NPUNativeFunctions::npu_dtype_cast(value, at::kFloat);
  }
  // Index demands self contiguous and matchs info.indexed_sizes, info.indexed_strides
  at::Tensor contiguousSelf = NpuUtils::format_contiguous(selfCast);
  auto info = AdvanceIndex::make_info(contiguousSelf, orig);
  auto indices = at::native::expandTensors(contiguousSelf, orig);
  auto broadcastSize = index_npu_output_size(contiguousSelf, indices);
  at::Tensor broadcastValue = NPUNativeFunctions::npu_broadcast(valueCast, broadcastSize);
  index_put_nocheck(
      contiguousSelf,
      broadcastValue,
      info.indexed_sizes,
      info.indexed_strides,
      info.indices,
      accumulate,
      contiguousSelf);
  NpuUtils::format_fresh_view(selfCast, contiguousSelf);
  if (accumulate && self.dtype() == at::kHalf) {
    selfCast = NPUNativeFunctions::npu_dtype_cast(selfCast, at::kHalf);
  }
  self.copy_(selfCast);
  return self;
}
} // namespace native
} // namespace at_npu
