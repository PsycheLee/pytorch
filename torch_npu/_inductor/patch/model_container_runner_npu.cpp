#include <iostream>
#include <stdio.h>
#include <torch/csrc/inductor/aoti_runner/model_container_runner_npu.h>

namespace torch::inductor {

AOTIModelContainerRunnerNpu::AOTIModelContainerRunnerNpu(
    const std::string& model_so_path,
    size_t num_models,
    const std::string& device_str,
    const std::string& cubin_dir)
    : AOTIModelContainerRunner(
          model_so_path,
          num_models,
          device_str,
          cubin_dir) {
            std::cerr <<"[DEBUG] in create func" << std::endl;
          }

AOTIModelContainerRunnerNpu::~AOTIModelContainerRunnerNpu() = default;


std::vector<at::Tensor> AOTIModelContainerRunnerNpu::run(
  const std::vector<at::Tensor>& inputs, void* stream_handle){
  c10_npu::NPUStream npu_stream = c10_npu::getCurrentNPUStream();
  std::cerr<<"[DEBUG] before ModelContainer run, stream = "<<npu_stream.stream()<<std::endl;
  return AOTIModelContainerRunner::run(
      inputs, reinterpret_cast<AOTInductorStreamHandle>(npu_stream.stream()));
}

std::vector<at::Tensor> AOTIModelContainerRunnerNpu::run_with_npu_stream(
    std::vector<at::Tensor>& inputs,
    c10_npu::NPUStream npu_stream) {
  return AOTIModelContainerRunner::run(
      inputs, reinterpret_cast<AOTInductorStreamHandle>(npu_stream.stream()));
}


std::unique_ptr<AOTIModelContainerRunner> create_aoti_runner_npu(
    const std::string& model_so_path,
    size_t num_models,
    const std::string& device_str,
    const std::string& cubin_dir) {
  std::cout <<"[DEBUG] in create_aoti_runner_npu" << std::endl;
  return std::make_unique<AOTIModelContainerRunnerNpu>(
      model_so_path, num_models, device_str, cubin_dir);
}

void RegistNpu() {
  std::cout << "[DEBUG] start regist npu" << std::endl;
  RegisterAOTIModelRunner register_npu_runner("npu", &create_aoti_runner_npu);
  std::cout << "[DEBUG] end regist npu" << std::endl;
}


} // namespace torch::inductor
