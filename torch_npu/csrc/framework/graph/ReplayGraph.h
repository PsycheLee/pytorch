#include <ATen/ATen.h>
#include <torch_npu/csrc/core/NPUStorageImpl.h>
#include <torch_npu/csrc/framework/graph/execute/GraphExecutor.h>

namespace at_npu {
namespace native {
using TensorVec = std::vector<at::Tensor>;

struct TensorInfo {
    TensorInfo(std::vector<int64_t> size, std::vector<int64_t> stride, int64_t offset,
               caffe2::TypeMeta type, torch_npu::NPUStorageDesc desc):
               sizes(size), strides(stride), storage_offset(offset), dtype(type),
               tensor_desc(desc) {}

    std::vector<int64_t> sizes;
    std::vector<int64_t> strides;
    int64_t storage_offset;
    caffe2::TypeMeta dtype;
    torch_npu::NPUStorageDesc tensor_desc;
};

struct ReplayGraphInputs {
    std::vector<TensorInfo> python_inputs_info;
    std::vector<ge::Tensor> graph_inputs_ge_tensors;
    std::vector<int64_t> inputs_mapping;
};

struct ReplayGraphOutputs {
    std::vector<TensorInfo> python_assigned_outputs_info;
    std::vector<TensorInfo> python_returnable_outputs_info;
    std::vector<TensorInfo> inner_outputs_info;
    std::vector<ge::Tensor> graph_outputs_ge_tensors;
    std::vector<at::Tensor> inner_outputs_tensors;
    std::vector<int64_t> assigned_outputs_mapping;
    std::vector<int64_t> returnable_outputs_mapping;
    std::vector<int64_t> inner_outputs_mapping;
};

struct ReplayGraphInfo {
    uint32_t graph_id_;
    ReplayGraphInputs inputs;
    ReplayGraphOutputs outputs;
};

class ReplayGraphCache {
public:
    ReplayGraphCache() = default;
    ReplayGraphCache(const ReplayGraphCache& other) = delete;
    ReplayGraphCache& operator=(const ReplayGraphCache& other) = delete;
    ReplayGraphCache(ReplayGraphCache&& other) = delete;
    ReplayGraphCache& operator=(ReplayGraphCache&& other) = delete;

    template <typename T, typename L>
    int64_t AddGraphCache(T hash_key_input, L& graph_list) {
        if (!replay_cache_flag_) {
            return 0;
        }
        int64_t index = 0;
        auto key = multi_hash(hash_key_input);
        auto cache_index = graph_cache_.find(key);
        if (cache_index == graph_cache_.end()) {
            index = graph_list.size();
            graph_cache_.emplace(key, index);
            ReplayGraphInfo info;
            graph_list.emplace_back(info);
        } else {
            index = cache_index->second;
            ReplayGraphInfo info;
            graph_list[index] = info;
        }
        return index;
    }

    template <typename T>
    int64_t ReturnGraphCache(T hash_key_input) {
        if (!replay_cache_flag_) {
            return 0;
        }
        auto cache_index = graph_cache_.find(multi_hash(hash_key_input));
        TORCH_CHECK(cache_index != graph_cache_.end(), "The graph is not generated when replay.");
        return cache_index->second;
    }

    template <typename T>
    bool FindGraphCache(T hash_key_input) {
        if (!replay_cache_flag_) {
            return true;
        }
        if (graph_cache_.empty() || (graph_cache_.find(multi_hash(hash_key_input)) == graph_cache_.end())) {
            return false;
        }
        return true;
    }
private:
    std::unordered_map<hash_t, std::size_t> graph_cache_;
    bool replay_cache_flag_ = true;
};

class ReplayGraphImpl {
public:
    ReplayGraphImpl() = default;
    ReplayGraphImpl(const ReplayGraphImpl& other) = delete;
    ReplayGraphImpl& operator=(const ReplayGraphImpl& other) = delete;
    ReplayGraphImpl(ReplayGraphImpl&& other) = delete;
    ReplayGraphImpl& operator=(ReplayGraphImpl&& other) = delete;

    void GenerateGraph(const at::TensorList& inputs, at::TensorList assigned_outputs,
                        at::TensorList returnable_outputs, bool retain_inner_output);
    TensorVec Replay(const at::TensorList& inputs, at::TensorList assigned_outputs);
    TensorVec GetInnerOutputs(const at::TensorList& inputs);
    bool ReplayCacheHit(const at::TensorList& inputs);

private:
    bool retain_inner_output_ = false;
    std::vector<ReplayGraphInfo> graph_infolist_;
    ReplayGraphCache replay_graph_cache_;
    int64_t FindMapping(const std::vector<int64_t>& graph_uid, const torch_npu::NpuGraphDesc& desc);
    void BuildReplayGraphInfo(const at::TensorList& tensors, std::vector<TensorInfo>& tensorinfo,
                                CombinedInfo& combinedinfo, std::vector<int64_t>& map);
    void SetInnerOutput(CombinedInfo& outputcombinedinfo, ReplayGraphInfo& graphinfo);
};

class ReplayGraph {
public:
    ReplayGraph() : replay_graph_(std::make_shared<ReplayGraphImpl>()) {};
    ~ReplayGraph() {
        replay_graph_ = nullptr;
    }
    ReplayGraph(const ReplayGraph& other) = default;
    ReplayGraph& operator=(const ReplayGraph& other) = default;
    ReplayGraph(ReplayGraph&& other) = default;
    ReplayGraph& operator=(ReplayGraph&& other) = default;

    void GenerateGraph(const at::TensorList& inputs, at::TensorList assigned_outputs,
                        at::TensorList returnable_outputs, bool retain_inner_output = false);
    TensorVec Replay(const at::TensorList& inputs, at::TensorList assigned_outputs);
    TensorVec GetInnerOutputs(const at::TensorList& inputs);
    bool ReplayCacheHit(const at::TensorList& inputs);

private:
    std::shared_ptr<ReplayGraphImpl> replay_graph_;
};
}
}