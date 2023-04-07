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

#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/framework/utils/AdvancedIndex.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/framework/graph/util/GraphModeGuard.h"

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

// Limitations of the aicore branch
bool check_index_aicore(const at::Tensor& self, const at::TensorList& indices, const at::IntArrayRef masks) {
  // The input of the aicore does not support float64.
  // Indices should start from dimension 0 of x and continuous.
  if (self.scalar_type() == at::kDouble || masks[0] == 0 || masks.size() > indices.size()) {
    return false;
  }

  if (indices.size() > 1) {
    // The dtype of indices only support int64, and all indices's shape is (n,).
    if (indices[0].scalar_type() != at::kLong || indices[0].dim() != 1) {
      return false;
    }
    for (int32_t idx = 1; idx < indices.size(); idx++) {
      if (indices[idx].scalar_type() != at::kLong ||
          indices[idx].dim() != 1 ||
          indices[idx].sizes() != indices[idx - 1].sizes()) {
        return false;
      }
    }
    if (self.dim() == indices.size()) {
      return true;
    }
  }

  if (indices.size() < 2) {
    if (indices[0].scalar_type() == at::kLong && indices[0].dim() == 1) {
      // Relax the scene : the dtype of indices is int64, the shape of the indices is 1d.
      return true;
    }
  }
  return false;
}

at::Tensor& index_out_nocheck_npu(
    const at::Tensor& self,
    const at::IntArrayRef masks,
    const at::TensorList& indices) {
  bool is_aicore = check_index_aicore(self, indices, masks);
  OpCommand cmd;
  at::Tensor result;
  if (!is_aicore) {
    auto output_size = index_npu_output_size(self, indices);
    result = OpPreparation::ApplyTensorWithFormat(self, output_size, ACL_FORMAT_ND);
    cmd.Name("Index")
        .Input(self)
        .Input(masks, at::kLong, CompileType::MEMORY_HOST_COMPILE_INDEPENDENT)
        .Input(result.sizes(), at::kLong, CompileType::MEMORY_HOST_COMPILE_INDEPENDENT);
    for (int i = 0; i < indices.size(); i++) {
      std::string name = "indices" + std::to_string(i);
      cmd.Input(indices[i], name);
    }
    cmd.Output(result)
        .Attr("_exclude_engines", (string)"AiCore")
        .Run();
  } else {
    bool is_casted = false;
    at::Tensor self_data = self;
    if (self.scalar_type() == at::kByte || self.scalar_type() == at::kBool) {
      is_casted = true;
      self_data = NPUNativeFunctions::npu_dtype_cast(self, at::kInt);
    }
    auto output_size = index_npu_output_size(self_data, indices);
    result = OpPreparation::ApplyTensorWithFormat(self_data, output_size, ACL_FORMAT_ND);

    if (indices.size() > 1) {
      at::Tensor make_sizes_tensor = at::tensor(masks, self_data.options().dtype(at::kLong));
      at::Tensor make_strides_tensor = at::tensor(result.sizes(), self_data.options().dtype(at::kLong));
      cmd.Name("Index")
          .Input(self_data, (string)"x")
          .Input(make_sizes_tensor, (string)"indexed_sizes")
          .Input(make_strides_tensor, (string)"indexed_strides");
      for (int i = 0; i < indices.size(); i++) {
        std::string name = "indices" + std::to_string(i);
        cmd.Input(indices[i], name);
      }
      cmd.DynamicInputReg(index_func, {{indices.size(), 3}})
          .Output(result)
          .Run();
    } else {
      cmd.Name("Index")
          .Input(self_data)
          .Input(masks, at::kLong, CompileType::MEMORY_HOST_COMPILE_INDEPENDENT)
          .Input(result.sizes(), at::kLong, CompileType::MEMORY_HOST_COMPILE_INDEPENDENT);
      if (indices[0].scalar_type() == at::kBool && masks.size() == 2 && indices.size() == 1) {
        // For the scene : x'shape is (n, m) and indices's shape is (m,),
        // and turn indices's shape to be (n, m).
        at::Tensor tmp_tensor = indices[0].unsqueeze(0);
        c10::SmallVector<int64_t, N> self_size = array_to_small_vector(self_data.sizes());
        at::Tensor full_indices = NPUNativeFunctions::npu_broadcast(tmp_tensor, self_size);
        cmd.Input(full_indices, "indices0");
      } else if (indices[0].scalar_type() == at::kBool && indices[0].sizes() != self_data.sizes()) {
        // For the scene : x'shape is (n, m) and indices's shape is (n,),
        // and turn indices's shape to be (n, m).
        at::Tensor tmp_tensor = indices[0].unsqueeze(1);
        c10::SmallVector<int64_t, N> self_size = array_to_small_vector(self_data.sizes());
        at::Tensor full_indices = NPUNativeFunctions::npu_broadcast(tmp_tensor, self_size);
        cmd.Input(full_indices, "indices0");
      } else {
        cmd.Input(indices[0], "indices0");
      }
      cmd.Output(result)
         .Run();
    }
    if (is_casted) {
      auto result_casted = NPUNativeFunctions::npu_dtype_cast(result, self.scalar_type());
      return result_casted;
    }
  }
  return result;
}

at::Tensor index_high_dims(const at::Tensor& self, std::vector<at::Tensor> indices) {
  // masks corresponds to indices. 0 indicates undefined tensor.
  at::SmallVector<int64_t, N> masks;
  std::vector<at::Tensor> all_defined_indices;
  for (int i = 0; i < indices.size(); i++) {
    if (indices[i].defined()) {
      all_defined_indices.emplace_back(indices[i]);
      masks.emplace_back(1);
      continue;
    }
    masks.emplace_back(0);
  }

  /**
   * When input.size(0) = 1, if the dtype of indices is int64,
   * and indices only for 0 dimension, can broadcast to output.
   */
  if (self.size(0) == 1 && masks.size() == 1 && masks[0] == 1 &&
      all_defined_indices[0].scalar_type() == at::kLong && all_defined_indices[0].dim() == 1) {
    c10::SmallVector<int64_t, N> output_size = array_to_small_vector(self.sizes());
    output_size[0] = all_defined_indices[0].size(0);
    at::Tensor result = NPUNativeFunctions::npu_broadcast(self, output_size);
    return result;
  }

  at::Tensor self_nd = NPUNativeFunctions::npu_format_cast(self, ACL_FORMAT_ND);

  // calculate the output result of the NPU
  auto result = index_out_nocheck_npu(self_nd, masks, all_defined_indices);

  return result;
}

at::Tensor NPUNativeFunctions::index(const at::Tensor& self, const torch::List<c10::optional<at::Tensor>>& orig) {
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

  // not to transpose at all scene
  return index_high_dims(self, indices);
}

} // namespace native
} // namespace at_npu
