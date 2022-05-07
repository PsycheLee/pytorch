// Copyright (c) 2020 Huawei Technologies Co., Ltd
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

#pragma once

#include <c10/npu/NPUGraph.h>
#include <c10/npu/NPUHashUtils.h>
#include <third_party/acl/inc/graph/tensor.h>

#include <unordered_map>

namespace at_npu {
namespace native {

using c10::npu::graph::Value;
using c10::npu::hash_utils::hash_t;
using c10::npu::hash_utils::multi_hash;


struct GraphCachedInfo {
  GraphCachedInfo() = default;
  GraphCachedInfo(const std::vector<ge::TensorDesc> &desc,
                  const std::map<std::int64_t, std::int64_t> &relations)
      : outputs_desc(desc), input_output_relations(relations) {};

public:
  std::vector<ge::TensorDesc> outputs_desc;
  std::map<std::int64_t, std::int64_t> input_output_relations;
};

class GraphCache {
public:
  c10::optional<uint32_t> GetCacheGraphId(
      const std::vector<hash_t>& inputs_topo_hash,
      const std::vector<hash_t>& inputs_shape_hash,
      const std::vector<hash_t>& outputs_topo_hash,
      const std::vector<hash_t>& outputs_shape_hash,
      uint32_t cur_graph_id);

  void AddGraphCachedInfo(const uint32_t graph_id, GraphCachedInfo info) {
    if (graph_info_cache_.find(graph_id) != graph_info_cache_.end()) {
      TORCH_WARN("Cur graph id" + std::to_string(graph_id) + " has been cached");
    }
    graph_info_cache_[graph_id] = std::move(info);
  }

  // reference wrapper to avoid copy
  c10::optional<std::reference_wrapper<GraphCachedInfo>> GetGraphCachedInfo(uint32_t graph_id) {
    auto iter = graph_info_cache_.find(graph_id);
    if (iter == graph_info_cache_.end()) {
      return c10::nullopt;
    } else {
      return std::ref(iter->second);
    }
  }


  static hash_t GetTensorTopoHash(
      const Value& graph_value,
      const ge::TensorDesc& tensor_desc);

  static hash_t GetTensorShapeHash(
      const hash_t& topo_hash,
      const ge::TensorDesc& tensor_desc);

private:
  static hash_t GetGraphTopoHash(
      const std::vector<hash_t>& inputs_topo_hash,
      const std::vector<hash_t>& outputs_topo_hash);

  static hash_t GetGraphShapeHash(
      const std::vector<hash_t>& inputs_shape_hash,
      const std::vector<hash_t>& outputs_shape_hash);

  std::unordered_map<hash_t, std::unordered_map<hash_t, uint32_t>> graph_cache_;

  std::unordered_map<uint32_t, GraphCachedInfo> graph_info_cache_;
};
} // namespace native
} // namespace at_npu
