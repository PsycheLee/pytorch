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

#include "pta_common.h"
#include "level2/aclnn_hardswish.h"
#include "torch_npu/csrc/framework/utils/KernelNpuOutputSize.h"
#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/framework/utils/OpPreparation.h"

namespace at_npu {
namespace native {

at::Tensor& hardswish_out_nocheck(const at::Tensor& self, at::Tensor& result) {
  OpCommand cmd;
  cmd.Name("HardSwish")
     .Input(self)
     .Output(result)
     .Run();

  return result;
}

at::Tensor& NPUNativeFunctions::hardswish_out(const at::Tensor& self, at::Tensor& result) {
  OpPreparation::CheckOut({self}, result, self);

  if (!NpuUtils::check_match(&result)) {
      at::Tensor contiguousResult = NpuUtils::format_contiguous(result);
      hardswish_out_nocheck(self, contiguousResult);
      NpuUtils::format_fresh_view(result, contiguousResult);
  } else {
      hardswish_out_nocheck(self, result);
  }
  
  return result;
}

at::Tensor NPUNativeFunctions::hardswish(const at::Tensor &self) {
  auto out_size = input_same_output_size(self);
  auto result = OpPreparation::ApplyTensorWithFormat(out_size, self.options(), CalcuOpUtil::GetTensorNpuFormat(self));

  EXEC_NPU_CMD(aclnnHardswish, self, result);
  return result;
}

// - func: hardswish_(Tensor(a!) self) -> Tensor(a!)
at::Tensor &NPUNativeFunctions::hardswish_(at::Tensor &self) {
  EXEC_NPU_CMD(aclnnInplaceHardswish, self);
  return self;
}

} // namespace native
} // namespace at_npu