#include <ATen/ops/scalar_tensor.h>
#include <c10/core/DeviceType.h>
#include <torch/extension.h>

#include <torch_npu/csrc/core/npu/NPUStream.h>
#include <torch_npu/csrc/inductor/aoti_runner/model_container_runner_npu.h>
#include <torch_npu/csrc/inductor/aoti_runtime/interface.h>
#include <torch_npu/csrc/inductor/aoti_runtime/utils.h>
#include <torch_npu/csrc/inductor/aoti_torch/utils.h>

#include <cstdint>
#include <string>
#include <vector>

namespace {

#if defined(_WIN32)
#define TEST_AOTI_EXPORT __declspec(dllexport)
#else
#define TEST_AOTI_EXPORT __attribute__((visibility("default")))
#endif

struct FakeAOTIModelContainer {
    std::string device_str;
};

void assert_npu_tensor(const at::Tensor& tensor, const char* op_name)
{
    TORCH_CHECK(
        tensor.device().type() == c10::DeviceType::PrivateUse1,
        op_name,
        " expects an NPU tensor");
}

uint64_t read_stream_value_from_outputs(
    const std::vector<at::Tensor>& outputs,
    const char* op_name)
{
    TORCH_CHECK(outputs.size() == 1, op_name, " should return exactly one output tensor");
    const auto& result = outputs[0];
    TORCH_CHECK(result.device().is_cpu(), op_name, " expects a CPU scalar output");
    TORCH_CHECK(result.scalar_type() == at::kLong, op_name, " expects an int64 output");
    TORCH_CHECK(result.dim() == 0, op_name, " expects a scalar output");
    return static_cast<uint64_t>(result.item<int64_t>());
}

std::string device_string_for_tensor(const at::Tensor& tensor)
{
    return "npu:" + std::to_string(tensor.device().index());
}

uint64_t run_runner_with_explicit_npu_stream_impl(
    const std::string& model_so_path,
    const at::Tensor& tensor,
    int64_t stream_id,
    int64_t stream_device_index)
{
    assert_npu_tensor(tensor, "run_runner_with_explicit_npu_stream");

    auto npu_stream = c10_npu::NPUStream::unpack3(
        static_cast<c10::StreamId>(stream_id),
        static_cast<c10::DeviceIndex>(stream_device_index),
        c10::DeviceType::PrivateUse1);
    torch::inductor::AOTIModelContainerRunnerNpu runner(
        model_so_path,
        1,
        device_string_for_tensor(tensor));
    auto outputs = runner.run_with_npu_stream({tensor}, npu_stream);
    return read_stream_value_from_outputs(outputs, "run_runner_with_explicit_npu_stream");
}

uint64_t run_runner_with_null_stream_impl(
    const std::string& model_so_path,
    const at::Tensor& tensor)
{
    assert_npu_tensor(tensor, "run_runner_with_null_stream");

    torch::inductor::AOTIModelContainerRunnerNpu runner(
        model_so_path,
        1,
        device_string_for_tensor(tensor));
    auto outputs = runner.run({tensor}, nullptr);
    return read_stream_value_from_outputs(outputs, "run_runner_with_null_stream");
}

} // namespace

extern "C" {

TEST_AOTI_EXPORT AOTIRuntimeError AOTInductorModelContainerCreateWithDevice(
    AOTInductorModelContainerHandle* container_handle,
    size_t /*num_models*/,
    const char* device_str,
    const char* /*cubin_dir*/)
{
    if (container_handle == nullptr || device_str == nullptr) {
        return AOTI_RUNTIME_FAILURE;
    }
    *container_handle = reinterpret_cast<AOTInductorModelContainerHandle>(
        new FakeAOTIModelContainer{device_str});
    return AOTI_RUNTIME_SUCCESS;
}

TEST_AOTI_EXPORT AOTIRuntimeError AOTInductorModelContainerDelete(
    AOTInductorModelContainerHandle container_handle)
{
    delete reinterpret_cast<FakeAOTIModelContainer*>(container_handle);
    return AOTI_RUNTIME_SUCCESS;
}

TEST_AOTI_EXPORT AOTIRuntimeError AOTInductorModelContainerGetNumOutputs(
    AOTInductorModelContainerHandle container_handle,
    size_t* ret_num_outputs)
{
    if (container_handle == nullptr || ret_num_outputs == nullptr) {
        return AOTI_RUNTIME_FAILURE;
    }
    *ret_num_outputs = 1;
    return AOTI_RUNTIME_SUCCESS;
}

TEST_AOTI_EXPORT AOTIRuntimeError AOTInductorModelContainerGetNumConstants(
    AOTInductorModelContainerHandle /*container_handle*/,
    size_t* num_constants)
{
    if (num_constants == nullptr) {
        return AOTI_RUNTIME_FAILURE;
    }
    *num_constants = 0;
    return AOTI_RUNTIME_SUCCESS;
}

TEST_AOTI_EXPORT AOTIRuntimeError AOTInductorModelContainerGetConstantName(
    AOTInductorModelContainerHandle /*container_handle*/,
    size_t /*idx*/,
    const char** name)
{
    if (name == nullptr) {
        return AOTI_RUNTIME_FAILURE;
    }
    *name = "";
    return AOTI_RUNTIME_SUCCESS;
}

TEST_AOTI_EXPORT AOTIRuntimeError AOTInductorModelContainerGetConstantOriginalFQN(
    AOTInductorModelContainerHandle /*container_handle*/,
    size_t /*idx*/,
    const char** original_fqn)
{
    if (original_fqn == nullptr) {
        return AOTI_RUNTIME_FAILURE;
    }
    *original_fqn = "";
    return AOTI_RUNTIME_SUCCESS;
}

TEST_AOTI_EXPORT AOTIRuntimeError AOTInductorModelContainerGetConstantDtype(
    AOTInductorModelContainerHandle /*container_handle*/,
    size_t /*idx*/,
    int32_t* dtype)
{
    if (dtype == nullptr) {
        return AOTI_RUNTIME_FAILURE;
    }
    *dtype = 0;
    return AOTI_RUNTIME_SUCCESS;
}

TEST_AOTI_EXPORT AOTIRuntimeError AOTInductorModelContainerUpdateConstantBuffer(
    AOTInductorModelContainerHandle /*container_handle*/,
    AOTInductorConstantMapHandle /*constant_map_handle*/,
    bool /*use_inactive*/,
    bool /*validate_full_update*/)
{
    return AOTI_RUNTIME_SUCCESS;
}

TEST_AOTI_EXPORT AOTIRuntimeError AOTInductorModelContainerUpdateInactiveConstantBuffer(
    AOTInductorModelContainerHandle /*container_handle*/,
    AOTInductorConstantMapHandle /*constant_map_handle*/)
{
    return AOTI_RUNTIME_SUCCESS;
}

TEST_AOTI_EXPORT AOTIRuntimeError AOTInductorModelContainerRunConstantFolding(
    AOTInductorModelContainerHandle /*container_handle*/,
    bool /*use_inactive*/,
    AOTInductorStreamHandle /*stream_handle*/,
    AOTIProxyExecutorHandle /*proxy_executor_handle*/)
{
    return AOTI_RUNTIME_SUCCESS;
}

TEST_AOTI_EXPORT AOTIRuntimeError AOTInductorModelContainerSwapConstantBuffer(
    AOTInductorModelContainerHandle /*container_handle*/)
{
    return AOTI_RUNTIME_SUCCESS;
}

TEST_AOTI_EXPORT AOTIRuntimeError AOTInductorModelContainerGetCallSpec(
    AOTInductorModelContainerHandle /*container_handle*/,
    const char** in_spec,
    const char** out_spec)
{
    if (in_spec == nullptr || out_spec == nullptr) {
        return AOTI_RUNTIME_FAILURE;
    }
    *in_spec = "[]";
    *out_spec = "[]";
    return AOTI_RUNTIME_SUCCESS;
}

TEST_AOTI_EXPORT AOTIRuntimeError AOTInductorModelContainerRun(
    AOTInductorModelContainerHandle container_handle,
    AtenTensorHandle* input_handles,
    size_t num_inputs,
    AtenTensorHandle* output_handles,
    size_t num_outputs,
    AOTInductorStreamHandle stream_handle,
    AOTIProxyExecutorHandle /*proxy_executor_handle*/)
{
    if (container_handle == nullptr || output_handles == nullptr || num_outputs != 1 || stream_handle == nullptr) {
        return AOTI_RUNTIME_FAILURE;
    }

    auto inputs = torch::aot_inductor::steal_from_raw_handles_to_raii_handles(input_handles, num_inputs);
    (void)inputs;

    const auto stream_value = static_cast<int64_t>(reinterpret_cast<intptr_t>(stream_handle));
    auto result = at::scalar_tensor(
        stream_value,
        at::TensorOptions().device(at::kCPU).dtype(at::kLong));
    output_handles[0] = torch::aot_inductor::new_tensor_handle(std::move(result));
    return AOTI_RUNTIME_SUCCESS;
}

TEST_AOTI_EXPORT AOTIRuntimeError AOTInductorModelContainerRunSingleThreaded(
    AOTInductorModelContainerHandle container_handle,
    AtenTensorHandle* input_handles,
    size_t num_inputs,
    AtenTensorHandle* output_handles,
    size_t num_outputs,
    AOTInductorStreamHandle stream_handle,
    AOTIProxyExecutorHandle proxy_executor_handle)
{
    return AOTInductorModelContainerRun(
        container_handle,
        input_handles,
        num_inputs,
        output_handles,
        num_outputs,
        stream_handle,
        proxy_executor_handle);
}

} // extern "C"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m)
{
    m.def(
        "run_runner_with_explicit_npu_stream",
        &run_runner_with_explicit_npu_stream_impl);
    m.def(
        "run_runner_with_null_stream",
        &run_runner_with_null_stream_impl);
}
