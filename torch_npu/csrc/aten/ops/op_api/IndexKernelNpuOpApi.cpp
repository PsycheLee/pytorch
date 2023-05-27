// Copyright (c) 2023, Huawei Technologies.All rights reserved.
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

#include <third_party/acl/inc/op_proto/index_ops.h>

#include "pta_common.h"
#include <third_party/acl/inc/acl/op_api/aclnn_index.h>

#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/framework/utils/AdvancedIndex.h"
#include "torch_npu/csrc/framework/graph/util/GraphModeGuard.h"
#include "torch_npu/csrc/framework/utils/KernelNpuOutputSize.h"
#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/framework/utils/OpPreparation.h"
#include "torch_npu/csrc/aten/NPUNativeOpApiFunctions.h"

namespace at_npu {
namespace native {
namespace {
DynamicInputRegFunc index_func =
  [](DyNumAndIndex num_and_index, std::string op_name) -> ge::OperatorPtr {
    auto ge_op = std::make_shared<ge::op::Index>(op_name.c_str());
    ge_op->create_dynamic_input_byindex_indices(
        num_and_index.front().first, num_and_index.front().second);
    return ge_op;
  };
}

at::Tensor NPUNativeOpApiFunctions::index(const at::Tensor& self, const torch::List<c10::optional<at::Tensor>>& orig) {
  /**
   * In the cann framework, index operator belongs to the fourth type of
   * operator, which means that the execution of the index operator must go
   * through the dynamic shape execution framework. In this case, constructing
   * a large dynamic shape graph is not beneficial to the overall execution
   * performance, because more dynamic shape operators are introduced.
   * Therefore, when the fourth type of operator is encountered in graph
   * mode, the single op mode is switched to execute by default.
   */
  if (self.device().type() == at::kCPU) {
    return at::native::index(self, orig);
  }

  GraphModeGuard mode_guard(c10_npu::ModeKind::SINGLE_OP_MODE);

  at::native::checkIndexTensorTypes(orig);
  auto indices = AdvanceIndex::npu_expand_tensors(self, orig);

  // masks corresponds to indices. 0 indicates undefined tensor.
  at::SmallVector<int64_t, N> masks;
  std::vector<at::Tensor> allDefinedIndices;
  at::SmallVector<int64_t, N> zeroSize;
  zeroSize.emplace_back(0);
  at::Tensor zeroTensor = OpPreparation::ApplyTensor(self, zeroSize);
  for (int i = 0; i < indices.size(); i++) {
    if (indices[i].defined()) {
      allDefinedIndices.emplace_back(indices[i]);
      masks.emplace_back(1);
      continue;
    }
    allDefinedIndices.emplace_back(zeroTensor);
    masks.emplace_back(0);
  }

  /**
   * When input.size(0) = 1, if the dtype of indices is int64,
   * and indices only for 0 dimension, can broadcast to output.
   */
  if (self.size(0) == 1 && masks.size() == 1 && masks[0] == 1 &&
      allDefinedIndices[0].scalar_type() == at::kLong && allDefinedIndices[0].dim() == 1) {
    c10::SmallVector<int64_t, N> output_size = array_to_small_vector(self.sizes());
    output_size[0] = allDefinedIndices[0].size(0);
    at::Tensor result = NPUNativeFunctions::npu_broadcast(self, output_size);
    return result;
  }

  at::Tensor self_nd = NPUNativeFunctions::npu_format_cast(self, ACL_FORMAT_ND);

  bool is_casted = false;
  at::Tensor self_data = self_nd;
  if (self.scalar_type() == at::kByte || self.scalar_type() == at::kBool) {
    is_casted = true;
    self_data = NPUNativeFunctions::npu_dtype_cast(self_nd, at::kInt);
  }
  auto output_size = index_npu_output_size(self_data, indices);
  auto result = OpPreparation::ApplyTensorWithFormat(self_data, output_size, ACL_FORMAT_ND);

  // calculate the output result of the NPU
  at::TensorList indicesTensorList = allDefinedIndices;
  EXEC_NPU_CMD(aclnnIndex, self_data, indicesTensorList, result);

  if (is_casted) {
    auto result_casted = NPUNativeFunctions::npu_dtype_cast(result, self.scalar_type());
    return result_casted;
  }

  return result;
}

} // namespace native
} // namespace at_npu
