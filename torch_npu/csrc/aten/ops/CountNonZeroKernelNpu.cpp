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

#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"

namespace at_npu {
namespace native {

at::Tensor count_nonzero_nocheck(at::Tensor &result, const at::Tensor &self,
                                 at::IntArrayRef dim) {
  OpCommand cmd;
  cmd.Name("CountNonZero")
     .Input(self)
     .Output(result)
     .Attr("dims", dim)
     .Run();

  return result;
}
at::Tensor NPUNativeFunctions::count_nonzero(const at::Tensor &self,
                                             at::IntArrayRef dim) {
  at::ScalarType result_dtype = at::kLong;
  auto output_size = reduce_ops_npu_output_size(self, dim, false);
  at::Tensor result = OpPreparation::ApplyTensorWithSizes(
      output_size, self.options().dtype(at::kLong));
  count_nonzero_nocheck(result, self, dim);
  return result;
}

at::Tensor NPUNativeFunctions::count_nonzero(const at::Tensor &self,
                                             c10::optional<int64_t> dim) {
  at::IntArrayRef dim_;
  if (dim.has_value()) {
    return count_nonzero(self, at::IntArrayRef{dim.value()});
  } else {
    return count_nonzero(self, at::IntArrayRef{});
  }
}

}  // namespace native
}  // namespace at_npu
