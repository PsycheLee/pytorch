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

#include "ReplayGraph.h"

#include <ATen/ATen.h>
#include <torch_npu/csrc/aten/NPUNativeFunctions.h>
#include <torch_npu/csrc/core/npu/NPUCachingAllocator.h>
#include <torch_npu/csrc/core/npu/NPUFunctions.h>
#include <torch_npu/csrc/framework/graph/util/NPUGraphContextManager.h>
#include <torch_npu/csrc/framework/graph/execute/GraphExecutor.h>
#include <torch_npu/csrc/framework/graph/scalar/ScalarMemoryOps.h>
#include <torch_npu/csrc/framework/graph/util/ATenGeBridge.h>
#include <torch_npu/csrc/framework/graph/util/GraphUtils.h>
#include <torch_npu/csrc/framework/graph/util/NPUHashUtils.h>


namespace at_npu {
namespace native {
bool ReplayGraphImpl::ReplayCacheHit(const at::TensorList& inputs) {
    TORCH_CHECK(!inputs.empty(), "Input tensorlist must have one tensor at least");
    auto input_tensor_shape = inputs.front().sizes();
    if (replay_graph_cache_.empty() || (replay_graph_cache_.find(multi_hash(input_tensor_shape))
        == replay_graph_cache_.end())) {
            return false;
        }
    return true;
}

void ReplayGraphImpl::SetInputGeTensor(ReplayGraphInfo& graphinfo, const at::TensorList& inputs) {
    for (size_t i = 0; i < inputs.size(); ++i) {
        int64_t idx = graphinfo.inputs.mapping[i];
        if (idx >= 0) {
            ge::TensorDesc tensor_desc = ATenGeBridge::InferGeTenosrDesc(
                graphinfo.inputs.at_tensor_info[i].storage_desc,
                graphinfo.inputs.graph_desc_info[i].graph_value.GetRealDtype());
            TORCH_CHECK(idx < graphinfo.graph_inputs_ge_tensors.size(),
                        "replay model internal error, please feedback bug. ",
                        "idx < graphinfo.graph_inputs_ge_tensors.size(), ",
                        " idx: ", idx,
                        " graphinfo.graph_inputs_ge_tensors.size(): ",
                        graphinfo.graph_inputs_ge_tensors.size());
            if (NpuUtils::check_match(&inputs[i])) {
                auto data_ptr = inputs[i].data_ptr();
                TORCH_CHECK(data_ptr != nullptr, "Input for replay graph must have data ptr");
                size_t numel = NPUNativeFunctions::get_storage_size(inputs[i]);
                graphinfo.graph_inputs_ge_tensors[idx] = ATenGeBridge::MakeGeTensor(tensor_desc,
                    data_ptr, numel * inputs[i].itemsize());

                std::cout<<"----SetInputGeTensor "<<i<<",  emplace:shape";
                for (auto it: tensor_desc.GetShape().GetDims()){
                  std::cout<<" "<<it;
                };
                std::cout<<",  emplace: idx "<<idx;
                std::cout<<", at-tensor ptr "<<(void *) data_ptr;
                std::cout<<", ge-tensor ptr "<<(void *) (graphinfo.graph_inputs_ge_tensors[idx].GetData())<<std::endl;
            } else {
                auto contiguous_input = NpuUtils::format_contiguous(inputs[i]);
                auto data_ptr = contiguous_input.data_ptr();
                // auto data_ptr = inputs[i].data_ptr();
                TORCH_CHECK(data_ptr != nullptr, "Input for replay graph must have data ptr");
                size_t numel = NPUNativeFunctions::get_storage_size(contiguous_input);
                graphinfo.graph_inputs_ge_tensors[idx] = ATenGeBridge::MakeGeTensor(tensor_desc,
                    data_ptr, numel * inputs[i].itemsize());
                
                std::cout<<"----SetInputGeTensor "<<i<<",     contig="<<(inputs[i]).is_contiguous()<<",  emplace:shape";
                for (auto it: tensor_desc.GetShape().GetDims()){
                  std::cout<<" "<<it;
                };
                std::cout<<",  emplace: idx "<<idx;
                std::cout<<", at-tensor ptr "<<(void *) data_ptr;
                std::cout<<", ge-tensor ptr "<<(void *) (graphinfo.graph_inputs_ge_tensors[idx].GetData())<<std::endl;
            }
        }
    }
}

std::vector<at::Tensor> ReplayGraphImpl::SetOutputGeTensorAndSetReturnable(ReplayGraphInfo& graphinfo,
                                                                           AtTensorInfoAndMap& build_tensor_struct) {
    std::vector<at::Tensor> tmp_outputs;
    // std::cout<<"----graphinfo.graph_outputs_ge_tensors.size()  "<<graphinfo.graph_outputs_ge_tensors.size()<<std::endl;
    for (size_t i = 0; i < build_tensor_struct.at_tensor_info.size(); i++) {
        auto options = at::TensorOptions().dtype(build_tensor_struct.at_tensor_info[i].dtype)
                        .device(at_npu::key::NativeDeviceType);
        
        
        auto tensor = NPUNativeFunctions::empty_with_format(build_tensor_struct.at_tensor_info[i].sizes,
            optTypeMetaToScalarType(options.dtype_opt()), options.layout_opt(), options.device_opt(),
            options.pinned_memory_opt(), build_tensor_struct.at_tensor_info[i].storage_desc.npu_format_);
        int64_t idx = build_tensor_struct.mapping[i];
        size_t numel = NPUNativeFunctions::get_storage_size(tensor);
        ge::TensorDesc tensor_desc = ATenGeBridge::InferGeTenosrDesc(
            build_tensor_struct.at_tensor_info[i].storage_desc,
            build_tensor_struct.graph_desc_info[i].graph_value.GetRealDtype());
        TORCH_CHECK(idx < graphinfo.graph_outputs_ge_tensors.size(),
                    "replay model internal error, please feedback bug. ",
                    "idx < graphinfo.graph_outputs_ge_tensors.size(), ",
                    " idx: ", idx,
                    " graphinfo.graph_outputs_ge_tensors.size(): ",
                    graphinfo.graph_outputs_ge_tensors.size());

        if (idx == i) {
          graphinfo.graph_outputs_ge_tensors[i] = ATenGeBridge::MakeGeTensor(tensor_desc, tensor.data_ptr(),
                                                                                 numel * tensor.itemsize());
        } else {
          std::cout<<"----SetOutputGeTensor "<<idx<<" no need update."<<std::endl;
          graphinfo.graph_outputs_ge_tensors[i] = graphinfo.graph_outputs_ge_tensors[idx];
          tensor = tmp_outputs[idx];
        }

        tmp_outputs.emplace_back(tensor);
            
        std::cout<<"----SetOutputGeTensor "<<i<<", shape";
        for (auto it: tensor_desc.GetShape().GetDims()){
          std::cout<<" "<<it;
        }
        // std::cout<<", node_type  "<<build_tensor_struct.graph_desc_info[i].graph_value.GetCurNode()->GetOpType();
        std::cout<<", idx "<<idx;
        std::cout<<", at-tensor-ptr "<<(void *) (tensor.data_ptr());
        std::cout<<", ge-tensor-ptr "<<(void *) (graphinfo.graph_outputs_ge_tensors[i].GetData())<<std::endl;
    }
    return tmp_outputs;
}

std::vector<at::Tensor> ReplayGraphImpl::SetOutputGeTensor(ReplayGraphInfo& graphinfo) {
    std::vector<at::Tensor> returnable_outputs = SetOutputGeTensorAndSetReturnable(graphinfo,
                                                                                   graphinfo.returnable_outputs);
    return returnable_outputs;
}

std::vector<at::Tensor> ReplayGraphImpl::Replay(const at::TensorList& inputs, at::TensorList assigned_outputs) {
    TORCH_CHECK(!inputs.empty(), "Input tensorlist must have one tensor at least");
    auto input_tensor_shape = inputs.front().sizes();
    auto cache = replay_graph_cache_.find(multi_hash(input_tensor_shape));
    TORCH_CHECK(cache != replay_graph_cache_.end(), "The graph is not captured when replay");
    auto& graphinfo = cache->second;
    TORCH_CHECK(inputs.size() == graphinfo.inputs.at_tensor_info.size(),
                "Replay must have same num of inputs with generate graph ",
                inputs.size(), "-vs-", graphinfo.inputs.at_tensor_info.size());


    SetInputGeTensor(graphinfo, inputs);
    auto returnable_outputs = SetOutputGeTensor(graphinfo);
    // c10_npu::NPUStream stream = c10_npu::getCurrentNPUStream();
    // C10_NPU_CHECK(aclrtSynchronizeStream(stream));
    // for (auto itr : returnable_outputs) {
      // std::cout<<"-------before run ptr: "<<(void *) (itr.data_ptr());
      // auto cpu = itr.cpu();
      // std::cout<<",  "<<cpu[0]<<std::endl;
    // }
    
    GraphExecutor::GetInstance().RunGraph(graphinfo.graph_id_, graphinfo.graph_inputs_ge_tensors,
        graphinfo.graph_outputs_ge_tensors);
        

    // c10_npu::NPUStream stream = c10_npu::getCurrentNPUStream();
    // C10_NPU_CHECK(aclrtSynchronizeStream(stream));

    // for (auto itr : returnable_outputs) {
      // std::cout<<"-------after run ptr: "<<(void *) (itr.data_ptr());
      // auto cpu = itr.cpu();
      // std::cout<<",  "<<cpu[0]<<std::endl;
    // }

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

void ReplayGraphImpl::BuildReplayGraphInfo(const at::TensorList& tensors, AtTensorInfoAndMap& build_tensor_struct,
                                           CombinedInfo& combinedinfo) {
    const auto& unique_ids = combinedinfo.unique_ids;
    for (const auto& tensor : tensors) {
        torch_npu::NPUStorageDesc& storage_desc = torch_npu::NPUBridge::GetNpuStorageImpl(tensor)->npu_desc_;
        build_tensor_struct.at_tensor_info.emplace_back(TensorInfo(tensor.sizes().vec(),
            tensor.strides().vec(), tensor.storage_offset(), tensor.dtype(), storage_desc));
        torch_npu::NpuGraphDesc& graph_desc = torch_npu::NPUBridge::
                                    GetNpuStorageImpl(tensor)->get_mutable_npu_graph_desc();
        build_tensor_struct.graph_desc_info.emplace_back(graph_desc);
        build_tensor_struct.mapping.emplace_back(FindMapping(unique_ids, graph_desc));
        std::cout<<"----emplace: shape";
        for (auto it: tensor.sizes().vec()){
          std::cout<<" "<<it;
        }
        std::cout<<"----emplace: map";
        for (auto it: unique_ids){
          std::cout<<" "<<it;
        }
        std::cout<<", "<<graph_desc.unique_id<<std::endl;
    }
}

void ReplayGraphImpl::BuildReplayGraphInfoAll(const at::TensorList& inputs, at::TensorList assigned_outputs,
                                              at::TensorList returnable_outputs, CombinedInfo& input_infos,
                                              CombinedInfo& output_infos, ReplayGraphInfo& graphinfo) {
    std::cout<<"----BuildReplayGraphInfo::input_infos"<<std::endl;
    BuildReplayGraphInfo(inputs, graphinfo.inputs, input_infos);
    
    // std::cout<<"----BuildReplayGraphInfo::assigned_outputs"<<std::endl;
    // BuildReplayGraphInfo(assigned_outputs, graphinfo.assigned_outputs, output_infos);
    std::cout<<"----BuildReplayGraphInfo::returnable_outputs"<<std::endl;
    BuildReplayGraphInfo(returnable_outputs, graphinfo.returnable_outputs, output_infos);
}

void ReplayGraphImpl::SetInnerOutput(CombinedInfo& outputcombinedinfo, ReplayGraphInfo& graphinfo) {
    std::vector<int64_t> id_mask;
    const auto& out_ids = outputcombinedinfo.unique_ids;
    id_mask.resize(out_ids.size());
    for (auto map_id : graphinfo.returnable_outputs.mapping) {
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

    std::cout<<"------fuck inner output-------------"<<output_storages.size()<<std::endl;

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
                graphinfo.inner_outputs.mapping.emplace_back(i);
                graphinfo.inner_outputs.graph_desc_info.emplace_back(graph_desc);
                graphinfo.inner_outputs.at_tensor_info.emplace_back(TensorInfo(sizes, strides,
                    storage_desc.base_offset_, storage_desc.data_type_, storage_desc));
                break;
            }
        }
    }

    graphinfo.inner_outputs_tensors.clear();
    for (size_t i = 0; i < graphinfo.inner_outputs.at_tensor_info.size(); i++) {
        int64_t idx = graphinfo.inner_outputs.mapping[i];
        TORCH_CHECK(idx < output_storages.size(), "replay model internal error, please feedback bug. ",
                    "idx < output_storages.size(), ",
                    " idx: ", idx,
                    " output_storages.size(): ", output_storages.size());
        c10::intrusive_ptr<c10::StorageImpl> storage_impl = c10::intrusive_ptr<c10::StorageImpl>::
                                                unsafe_reclaim_from_nonowning(output_storages[idx]);
        auto tensor = at::detail::make_tensor<torch_npu::NPUTensorImpl>(storage_impl, storage_impl,
                                                                    graphinfo.inner_outputs.at_tensor_info[i].dtype);
        graphinfo.inner_outputs_tensors.emplace_back(tensor);
    }
}

void ReplayGraphImpl::GetInputUniqueId(CombinedInfo& input_infos) {
    auto input_storages = NpuGraphContextManager::GetInstance().GetAllInputStorages(c10_npu::current_device());
    for (const auto& input_storage : input_storages) {
        torch_npu::NpuGraphDesc& graph_desc =
                torch_npu::NPUBridge::GetNpuStorageImpl(input_storage)->get_mutable_npu_graph_desc();
        auto data_node = graph_desc.graph_value.GetDataNode();
        if (data_node.value()->GetOpType() == "Data") {
            input_infos.unique_ids.emplace_back(graph_desc.unique_id);
        } else {
            input_infos.unique_ids.emplace_back(-1);
        }
    }
    return;
}

void ReplayGraphImpl::GetOutputUniqueId(CombinedInfo& output_infos, at::TensorList returnable_outputs) {
    for (auto & output_tensor : returnable_outputs){
      auto output_storage = output_tensor.storage().unsafeGetStorageImpl();
      torch_npu::NpuGraphDesc& graph_desc =
          torch_npu::NPUBridge::GetNpuStorageImpl(output_storage)->get_mutable_npu_graph_desc();
      output_infos.unique_ids.emplace_back(graph_desc.unique_id);
    }
    return;
}

void ReplayGraphImpl::ClearGraphExecutor() {
    ScalarMemContext::GetContext().Reset();
    GraphExecutor::GetInstance().ResetGraphOutputs();
    GraphExecutor::GetInstance().RefreshGraphInputs();
    GraphExecutor::GetInstance().ClearDataStore();
}


void ReplayGraphImpl::GenerateGraph(const at::TensorList& inputs, at::TensorList assigned_outputs,
                                    at::TensorList returnable_outputs, bool retain_inner_output) {
    TORCH_CHECK(!inputs.empty(), "Input tensorlist must have one tensor at least");
    auto input_tensor_shape = inputs.front().sizes();
    auto key = multi_hash(input_tensor_shape);
    auto cache = replay_graph_cache_.find(key);
    ReplayGraphInfo info;
    if (cache == replay_graph_cache_.end()) {
        replay_graph_cache_.insert(std::make_pair(key, info));
    } else {
        replay_graph_cache_[key] = info;
    }
    auto& graphinfo = replay_graph_cache_[key];

    GraphExecutor::GetInstance().CheckDeviceIdAndInit();
    ScalarMemContext::GetContext().ExecuteH2D(c10_npu::getCurrentNPUStream());
    auto input_info = GraphExecutor::GetInstance().GetInputCombinedInfo();
    // auto output_info = GraphExecutor::GetInstance().GetOutputCombinedInfo();
    auto output_info = GraphExecutor::GetInstance().GetCompileOutputCombinedInfo(returnable_outputs);
    GetInputUniqueId(input_info);
    GetOutputUniqueId(output_info, returnable_outputs);

    
    graphinfo.graph_inputs_ge_tensors = input_info.tensors;
    graphinfo.graph_outputs_ge_tensors = output_info.tensors;

    std::cout<<"-------input_info.unique_ids";
    for (auto it: input_info.unique_ids){
      std::cout<<" "<<it;
    }
    std::cout<<std::endl;
    std::cout<<"-------output_info.unique_ids";
    for (auto it: output_info.unique_ids){
      std::cout<<" "<<it;
    }
    std::cout<<std::endl;
    /*
    std::cout<<"-------input_info.tensors"<<std::endl;
    for (auto it: input_info.tensors){
      for (auto it2 : it.GetTensorDesc().GetShape().GetDims()){
        std::cout<<" "<<it2;
      }
      std::cout<<", data_ptr: "<<(void *)it.GetData()<<" , ";
    }
    std::cout<<std::endl;
    std::cout<<"-------output_info.tensors"<<std::endl;
    for (auto it: output_info.tensors){
      for (auto it2 : it.GetTensorDesc().GetShape().GetDims()){
        std::cout<<" "<<it2;
      }
      std::cout<<", data_ptr: "<<(void *)it.GetData()<<" , ";
    }
    std::cout<<std::endl;
    */
    
    TORCH_CHECK(input_info.unique_ids.size() == graphinfo.graph_inputs_ge_tensors.size(),
                "replay model internal error, please feedback bug. ",
                "input_info.unique_ids.size() == graphinfo.graph_inputs_ge_tensors.size(), ",
                " input_info.unique_ids.size(): ", input_info.unique_ids.size(),
                " graphinfo.graph_inputs_ge_tensors.size(): ", graphinfo.graph_inputs_ge_tensors.size());
    // TORCH_CHECK(output_info.unique_ids.size() == graphinfo.graph_outputs_ge_tensors.size(),
                // "replay model internal error, please feedback bug. ",
                // "output_info.unique_ids.size() == graphinfo.graph_outputs_ge_tensors.size(), ",
                // " output_info.unique_ids.size(): ", output_info.unique_ids.size(),
                // " graphinfo.graph_outputs_ge_tensors.size(): ", graphinfo.graph_outputs_ge_tensors.size());
    BuildReplayGraphInfoAll(inputs, assigned_outputs, returnable_outputs, input_info, output_info, graphinfo);

    bool is_cache_hit = false;
    graphinfo.graph_id_ = GraphExecutor::GetInstance().GetGraphIdDependOnCompileTypeAndCache(
        input_info, output_info, is_cache_hit, returnable_outputs);


    ClearGraphExecutor();
    return;
}

std::vector<at::Tensor> ReplayGraphImpl::GetInnerOutputs(const at::TensorList& inputs) {
    TORCH_CHECK(!inputs.empty(), "Input tensorlist must have one tensor at least");
    auto input_tensor_shape = inputs.front().sizes();
    auto cache = replay_graph_cache_.find(multi_hash(input_tensor_shape));
    TORCH_CHECK(cache != replay_graph_cache_.end(), "The graph is not captured when replay");
    auto& graphinfo = cache->second;
    TORCH_CHECK(this->retain_inner_output_ , "Get inner outputs should set retain_inner_output as true");
    return graphinfo.inner_outputs_tensors;
}

std::vector<at::Tensor> ReplayGraph::Replay(const at::TensorList& inputs, at::TensorList assigned_outputs) {
    TORCH_CHECK(this->replay_graph_ != nullptr, "replay_graph_ == nullptr !")
    return this->replay_graph_->Replay(inputs, assigned_outputs);
}

void ReplayGraph::GenerateGraph(const at::TensorList& inputs, at::TensorList assigned_outputs,
                                at::TensorList returnable_outputs, bool retain_inner_output) {
    TORCH_CHECK(this->replay_graph_ != nullptr, "replay_graph_ == nullptr !");
    this->replay_graph_->GenerateGraph(inputs, assigned_outputs, returnable_outputs, retain_inner_output);
    return;
}

std::vector<at::Tensor> ReplayGraph::GetInnerOutputs(const at::TensorList& inputs) {
    TORCH_CHECK(this->replay_graph_ != nullptr, "replay_graph_ == nullptr !");
    return this->replay_graph_->GetInnerOutputs(inputs);
}

bool ReplayGraph::ReplayCacheHit(const at::TensorList& inputs) {
    TORCH_CHECK(this->replay_graph_ != nullptr, "replay_graph_ == nullptr !");
    return this->replay_graph_->ReplayCacheHit(inputs);
}
}
}
