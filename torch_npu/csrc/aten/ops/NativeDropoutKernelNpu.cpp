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

#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"

namespace at_npu {
namespace native {

std::tuple<at::Tensor, at::Tensor> NPUNativeFunctions::native_dropout(const at::Tensor& input, double p, c10::optional<bool> train){
  bool dropout_train = (!train.has_value()) ? true : train.value();
  at::TensorOptions options = input.options();
  bool isNotJitCompile = env::CheckJitDisable();
  int64_t numels;
  auto desc_ = torch_npu::NPUBridge::GetNpuStorageImpl(input)->get_npu_desc();
  numels = isNotJitCompile ? c10::multiply_integers(desc_.storage_sizes_) : input.numel();

  uint32_t length = (numels + 128 - 1) / 128 * 128;
  if ((input.numel() == 0) || (p == 0 || !train) || (p == 1)) {
    return std::make_tuple(input, NPUNativeFunctions::ones({length / 8}, at::kByte, options.layout(), options.device(), options.pinned_memory()));
  }
  return NPUNativeFunctions::_npu_dropout(input, p);
}

} // namespace native
} // namespace at_npu
