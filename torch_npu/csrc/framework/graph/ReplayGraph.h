#include <ATen/ATen.h>
#include <torch_npu/csrc/core/NPUStorageImpl.h>
#include <torch_npu/csrc/framework/graph/execute/GraphExecutor.h>

namespace at_npu {
namespace native {

struct TensorInfo {
    TensorInfo(const std::vector<int64_t>& size, const std::vector<int64_t>& stride, const int64_t& offset,
               const caffe2::TypeMeta& type, const torch_npu::NPUStorageDesc& desc):
               sizes(size), strides(stride), storage_offset(offset), dtype(type),
               tensor_desc(desc) {}

    std::vector<int64_t> sizes;
    std::vector<int64_t> strides;
    int64_t storage_offset = 0;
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
    uint32_t graph_id_ = 0;
    ReplayGraphInputs inputs;
    ReplayGraphOutputs outputs;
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
    std::vector<at::Tensor> Replay(const at::TensorList& inputs, at::TensorList assigned_outputs);
    std::vector<at::Tensor> GetInnerOutputs(const at::TensorList& inputs);
    bool ReplayCacheHit(const at::TensorList& inputs);

private:
    bool retain_inner_output_ = false;
    std::vector<ReplayGraphInfo> graph_infolist_;
    std::unordered_map<hash_t, size_t> replay_graph_cache_;
    int64_t FindMapping(const std::vector<int64_t>& graph_uid, const torch_npu::NpuGraphDesc& desc);
    void BuildReplayGraphInfo(const at::TensorList& tensors, std::vector<TensorInfo>& tensorinfo,
                                CombinedInfo& combinedinfo, std::vector<int64_t>& map);
    void SetInnerOutput(CombinedInfo& outputcombinedinfo, ReplayGraphInfo& graphinfo);
    void GetInputUniqueId(CombinedInfo& input_infos);
    void GetOutputUniqueId(CombinedInfo& output_infos);
    void BuildReplayGraphInfoAll(const at::TensorList& inputs, at::TensorList assigned_outputs,
                                at::TensorList returnable_outputs, CombinedInfo& input_infos,
                                CombinedInfo& output_infos, ReplayGraphInfo& graphinfo);
    void ClearGraphExecutor();
    void SetInputGeTensor(ReplayGraphInfo& graphinfo, const at::TensorList& inputs);
    std::vector<at::Tensor> SetOutputGeTensor(ReplayGraphInfo& graphinfo,
                                              at::TensorList assigned_outputs);
    std::vector<at::Tensor> SetOutputGeTensorAndSetReturnable(ReplayGraphInfo& graphinfo,
                                                            std::vector<TensorInfo>& info,
                                                            std::vector<int64_t>& map);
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
    std::vector<at::Tensor> Replay(const at::TensorList& inputs, at::TensorList assigned_outputs);
    std::vector<at::Tensor> GetInnerOutputs(const at::TensorList& inputs);
    bool ReplayCacheHit(const at::TensorList& inputs);

private:
    std::shared_ptr<ReplayGraphImpl> replay_graph_;
};
}
}