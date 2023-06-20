// Copyright (c) 2023 Huawei Technologies Co., Ltd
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

#include "torch_npu/csrc/aten/ops/op_api/op_api_common.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/aten/NPUNativeOpApiFunctions.h"

namespace at_npu {
namespace native {

at::Tensor& NPUNativeOpApiFunctions::index_fill_(at::Tensor& self, int64_t dim, const at::Tensor& index,
                                                 const at::Tensor& value) {
  DO_COMPATIBILITY(aclnnInplaceIndexFillTensor, NPUNativeFunctions::index_fill_(self, dim, index, value));
  at::Scalar value_scalar = value.item();
  std::vector<int> index_vector;
  for (int i = 0; i < index.sizes()[0]; i++) {
    int index_temp = index[i].item().to<int>();
    index_vector.push_back(index_temp);
  }
  at::IntArrayRef index_array = at::IntArrayRef(index_vector);

  EXEC_NPU_CMD(aclnnInplaceIndexFillTensor, self, dim, index_array, value_scalar);
  return self;
}
}  // namespace native
}  // namespace at_npu