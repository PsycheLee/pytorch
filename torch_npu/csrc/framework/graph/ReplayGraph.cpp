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

#include <ATen/ATen.h>
#include "ReplayGraph.h"
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUFunctions.h>
#include <torch_npu/csrc/framework/graph/util/NPUGraphContextManager.h>
#include <torch_npu/csrc/framework/graph/execute/GraphExecutor.h>
#include <torch_npu/csrc/framework/graph/scalar/ScalarMemoryOps.h>
#include <torch_npu/csrc/framework/graph/util/GraphUtils.h>
#include <torch_npu/csrc/framework/graph/util/NPUHashUtils.h>
#include <torch_npu/csrc/aten/NPUNativeFunctions.h>

namespace at_npu {
namespace native {
bool ReplayGraphImpl::ReplayCacheHit(const at::TensorList& inputs) {
    auto input_tensor_shape = inputs[0].sizes();
    return replay_graph_cache_.FindGraphCache(input_tensor_shape);
}

TensorVec ReplayGraphImpl::Replay(const at::TensorList& inputs, at::TensorList assigned_outputs) {
    int64_t info_list_index = 0;
    auto input_tensor_shape = inputs[0].sizes();
    info_list_index = replay_graph_cache_.ReturnGraphCache(input_tensor_shape);
    auto &graphinfo = graph_infolist_[info_list_index];
    TORCH_CHECK(inputs.size() == graphinfo.inputs.python_inputs_info.size(),
                "Replay must have same num of inputs with generate graph");
    TORCH_CHECK(assigned_outputs.size() == graphinfo.outputs.python_assigned_outputs_info.size(),
                "Replay must have same num of assigned outputs with generate graph");

    for (size_t i = 0; i < inputs.size(); i++) {
        const int64_t& idx = graphinfo.inputs.inputs_mapping[i];
        if (idx >= 0) {
            if (NpuUtils::check_match(&inputs[i])) {
                auto data_ptr = inputs[i].data_ptr();
                TORCH_CHECK(data_ptr != nullptr, "Input for replay graph must have data ptr");
                size_t numel = NPUNativeFunctions::get_storage_size(inputs[i]);
                graphinfo.inputs.graph_inputs_ge_tensors[idx].SetData(reinterpret_cast<uint8_t*>(data_ptr),
                    numel * inputs[i].itemsize(), [](uint8_t* device_ptr) {return;});
            } else {
                auto contiguous_input = NpuUtils::format_contiguous(inputs[i]);
                auto data_ptr = contiguous_input.data_ptr();
                TORCH_CHECK(data_ptr != nullptr, "Input for replay graph must have data ptr");
                size_t numel = NPUNativeFunctions::get_storage_size(contiguous_input);
                graphinfo.inputs.graph_inputs_ge_tensors[idx].SetData(reinterpret_cast<uint8_t*>(data_ptr),
                    numel * contiguous_input.itemsize(), [](uint8_t* device_ptr) {return;});
            }
        }
    }

    for (size_t i = 0; i < assigned_outputs.size(); i++) {
        const int64_t& idx = graphinfo.outputs.assigned_outputs_mapping[i];
        size_t numel = NPUNativeFunctions::get_storage_size(assigned_outputs[i]);
        auto data_ptr = assigned_outputs[i].data_ptr();
        graphinfo.outputs.graph_outputs_ge_tensors[idx].SetData(reinterpret_cast<uint8_t*>(data_ptr),
            numel * assigned_outputs[i].itemsize(), [](uint8_t* device_ptr) {return;});
    }

    std::vector<at::Tensor> returnable_outputs = {};
    const std::vector<TensorInfo>& returnable_info = graphinfo.outputs.python_returnable_outputs_info;
    for (size_t i = 0; i < graphinfo.outputs.python_returnable_outputs_info.size(); i++) {
        auto options = at::TensorOptions().dtype(returnable_info[i].dtype).
                            device(at_npu::key::NativeDeviceType);
        auto tensor = NPUNativeFunctions::empty_with_format(returnable_info[i].sizes,
                                                            optTypeMetaToScalarType(options.dtype_opt()),
                                                            options.layout_opt(), options.device_opt(),
                                                            options.pinned_memory_opt(),
                                                            returnable_info[i].tensor_desc.npu_format_);
        const int64_t& idx = graphinfo.outputs.returnable_outputs_mapping[i];
        size_t numel = NPUNativeFunctions::get_storage_size(tensor);
        graphinfo.outputs.graph_outputs_ge_tensors[idx].SetData(reinterpret_cast<uint8_t *>(tensor.data_ptr()),
            numel * tensor.itemsize(), [](uint8_t* device_ptr) {return;});
        returnable_outputs.emplace_back(tensor);
    }

    if (this->retain_inner_output_) {
        graphinfo.outputs.inner_outputs_tensors.clear();
        const std::vector<TensorInfo>& inner_outputs_info = graphinfo.outputs.inner_outputs_info;
        for (size_t i = 0; i < graphinfo.outputs.inner_outputs_info.size(); i++) {
            auto options = at::TensorOptions().dtype(inner_outputs_info[i].dtype).
                                                device(at_npu::key::NativeDeviceType);
            auto tensor = NPUNativeFunctions::empty_with_format(inner_outputs_info[i].tensor_desc.base_sizes_,
                                                                optTypeMetaToScalarType(options.dtype_opt()),
                                                                options.layout_opt(), options.device_opt(),
                                                                options.pinned_memory_opt(),
                                                                inner_outputs_info[i].tensor_desc.npu_format_);
            const int64_t& idx = graphinfo.outputs.inner_outputs_mapping[i];
            size_t numel = NPUNativeFunctions::get_storage_size(tensor);
            graphinfo.outputs.graph_outputs_ge_tensors[idx].
                        SetData(reinterpret_cast<uint8_t *>(tensor.data_ptr()),
                                numel * tensor.itemsize(), [](uint8_t* device_ptr) {return;});
            graphinfo.outputs.inner_outputs_tensors.emplace_back(tensor);
        }
    }

    GraphExecutor::GetInstance().RunGraph(graphinfo.graph_id_, graphinfo.inputs.graph_inputs_ge_tensors,
        graphinfo.outputs.graph_outputs_ge_tensors);

    return returnable_outputs;
}

int64_t ReplayGraphImpl::FindMapping(const std::vector<int64_t>& graph_uid,
                                     const torch_npu::NpuGraphDesc& desc) {
    int64_t uid = desc.unique_id;
    for (size_t i = 0L; i < graph_uid.size(); i++) {
        if (uid == graph_uid[i]) {
            return i;
        }
    }
    return -1;
}

void ReplayGraphImpl::BuildReplayGraphInfo(const at::TensorList& tensors, std::vector<TensorInfo>& tensorinfo,
                                           CombinedInfo& combinedinfo, std::vector<int64_t>& map) {
    const auto& unique_ids = combinedinfo.unique_ids;
    for (const auto& tensor : tensors) {
        torch_npu::NPUStorageDesc& storage_desc = torch_npu::NPUBridge::GetNpuStorageImpl(tensor)->npu_desc_;
        tensorinfo.emplace_back(TensorInfo(tensor.sizes().vec(),
                                           tensor.strides().vec(), tensor.storage_offset(),
                                           tensor.dtype(), storage_desc));
        torch_npu::NpuGraphDesc& graph_desc = torch_npu::NPUBridge::
                                    GetNpuStorageImpl(tensor)->get_mutable_npu_graph_desc();
        map.emplace_back(FindMapping(unique_ids, graph_desc));
    }
}

void ReplayGraphImpl::SetInnerOutput(CombinedInfo& outputcombinedinfo, ReplayGraphInfo& graphinfo) {
    std::vector<int64_t> id_mask = {0};
    const auto& out_ids = outputcombinedinfo.unique_ids;
    id_mask.resize(out_ids.size());
    for (const auto& map_id : graphinfo.outputs.returnable_outputs_mapping) {
        id_mask[map_id] = 1;
    }

    auto full_output_storages = NpuGraphContextManager::GetInstance().
                                GetAllStorageOfLiveTensors(c10_npu::current_device());
    std::vector<c10::StorageImpl*> output_storages;
    for (const auto& s : full_output_storages) {
        if (!(GraphUtils::IsTensorWithoutNode(s) || GraphUtils::IsDataTensor(s))) {
            output_storages.emplace_back(s);
        }
    }

    for (size_t i = 0UL; i < id_mask.size(); i++) {
        if (id_mask[i] == 1) {
            continue;
        }
        const auto inner_id = out_ids[i];
        for (size_t storage_idx = 0; storage_idx < output_storages.size(); storage_idx++) {
            auto& graph_desc = torch_npu::NPUBridge::
                        GetNpuStorageImpl(output_storages[storage_idx])->get_mutable_npu_graph_desc();
            if (GraphUtils::IsTensorWithoutNode(output_storages[storage_idx])) {
                continue;
            }
            if (graph_desc.unique_id == inner_id) {
                graphinfo.outputs.inner_outputs_mapping.emplace_back(i);
                const auto& storage_desc = torch_npu::NPUBridge::
                                GetNpuStorageImpl(output_storages[storage_idx])->get_npu_desc();
                std::vector<int64_t> sizes;
                for (const auto& size : storage_desc.base_sizes_) {
                    sizes.emplace_back(size);
                }
                std::vector<int64_t> strides;
                for (const auto& stride : storage_desc.base_strides_) {
                    strides.emplace_back(stride);
                }
                graphinfo.outputs.inner_outputs_info.emplace_back(TensorInfo(sizes, strides,
                    storage_desc.base_offset_, storage_desc.data_type_, storage_desc));
                break;
            }
        }
    }

    graphinfo.outputs.inner_outputs_tensors.clear();
    for (size_t i = 0; i < graphinfo.outputs.inner_outputs_info.size(); i++) {
        const int64_t& idx = graphinfo.outputs.inner_outputs_mapping[i];
        c10::intrusive_ptr<c10::StorageImpl> storage_impl = c10::intrusive_ptr<c10::StorageImpl>::
                                                unsafe_reclaim_from_nonowning(output_storages[idx]);
        auto tensor = at::detail::make_tensor<torch_npu::NPUTensorImpl>(storage_impl, storage_impl,
        graphinfo.outputs.inner_outputs_info[i].dtype);
        graphinfo.outputs.inner_outputs_tensors.emplace_back(tensor);
    }
}

void ReplayGraphImpl::GenerateGraph(const at::TensorList& inputs, at::TensorList assigned_outputs,
                                    at::TensorList returnable_outputs, bool retain_inner_output) {
    auto input_tensor_shape = inputs[0].sizes();
    int64_t info_list_index = replay_graph_cache_.AddGraphCache(input_tensor_shape, graph_infolist_);
    auto& graphinfo = graph_infolist_[info_list_index];
    this->retain_inner_output_ = retain_inner_output;
    GraphExecutor::GetInstance().CheckDeviceIdAndInit();
    ScalarMemContext::GetContext().ExecuteH2D(c10_npu::getCurrentNPUStream());
    auto input_info = GraphExecutor::GetInstance().GetInputCombinedInfo();
    auto output_info = GraphExecutor::GetInstance().GetOutputCombinedInfo();
    const auto& out_ids = output_info.unique_ids;
    const auto& in_ids = input_info.unique_ids;

    for (const auto& ge_input_tensor : input_info.tensors) {
        graphinfo.inputs.graph_inputs_ge_tensors.emplace_back(ge_input_tensor);
    }

    for (const auto& ge_output_tensor : output_info.tensors) {
        graphinfo.outputs.graph_outputs_ge_tensors.emplace_back(ge_output_tensor);
    }

    BuildReplayGraphInfo(inputs, graphinfo.inputs.python_inputs_info, input_info,
                        graphinfo.inputs.inputs_mapping);
    BuildReplayGraphInfo(assigned_outputs, graphinfo.outputs.python_assigned_outputs_info, output_info,
                        graphinfo.outputs.assigned_outputs_mapping);
    BuildReplayGraphInfo(returnable_outputs, graphinfo.outputs.python_returnable_outputs_info, output_info,
                        graphinfo.outputs.returnable_outputs_mapping);

    bool is_cache_hit = false;
    graphinfo.graph_id_ = GraphExecutor::GetInstance().GetGraphIdDependOnCompileTypeAndCache(
        input_info, output_info, is_cache_hit);
    if (this->retain_inner_output_) {
        SetInnerOutput(output_info, graphinfo);
    }

    ScalarMemContext::GetContext().Reset();
    GraphExecutor::GetInstance().ResetGraphOutputs();
    GraphExecutor::GetInstance().RefreshGraphInputs();
    GraphExecutor::GetInstance().ClearDataStore();
    return;
}

TensorVec ReplayGraphImpl::GetInnerOutputs(const at::TensorList& inputs) {
    auto input_tensor_shape = inputs[0].sizes();
    auto info_list_index = replay_graph_cache_.ReturnGraphCache(input_tensor_shape);
    auto& graphinfo = graph_infolist_[info_list_index];
    if (this->retain_inner_output_) {
        return graphinfo.outputs.inner_outputs_tensors;
    }
    AT_ERROR("Get inner outputs should set retain_inner_output as true");
}

TensorVec ReplayGraph::Replay(const at::TensorList& inputs, at::TensorList assigned_outputs) {
    if (this->replay_graph_ == nullptr) {
        AT_ERROR("replay_graph_ == nullptr !");
    }
    return this->replay_graph_->Replay(inputs, assigned_outputs);
}

void ReplayGraph::GenerateGraph(const at::TensorList& inputs, at::TensorList assigned_outputs,
                                at::TensorList returnable_outputs, bool retain_inner_output) {
    if (this->replay_graph_ == nullptr) {
        AT_ERROR("replay_graph_ == nullptr !");
    }
    this->replay_graph_->GenerateGraph(inputs, assigned_outputs, returnable_outputs, retain_inner_output);
    return;
}

TensorVec ReplayGraph::GetInnerOutputs(const at::TensorList& inputs) {
    if (this->replay_graph_ == nullptr) {
        AT_ERROR("replay_graph_ == nullptr !");
    }
    return this->replay_graph_->GetInnerOutputs(inputs);
}

bool ReplayGraph::ReplayCacheHit(const at::TensorList& inputs) {
    if (this->replay_graph_ == nullptr) {
        AT_ERROR("replay_graph_ == nullptr !");
    }
    return this->replay_graph_->ReplayCacheHit(inputs);
}
}
}