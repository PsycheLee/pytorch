#include "GraphCommand.h"

#include "torch_npu/csrc/core/npu/NPURunMode.h"
#include "torch_npu/csrc/framework/graph/util/GraphUtils.h"
#include "torch_npu/csrc/framework/graph/scalar/ScalarMemoryOps.h"
//#include "torch_npu/csrc/core/npu/NPUCachingAllocator.h"
#include "torch_npu/csrc/framework/utils/OpPreparation.h"

namespace at_npu {
namespace native {
namespace {
const uint64_t kStringOffset = 16UL;
const std::string kStringDType = "string";
}
GraphCommand &GraphCommand::Name(const string &name) {
  graphCmd.SetName(name);
  return *this;
}

GraphCommand &GraphCommand::DynamicInputReg(DynamicInputRegFunc func, DyNumAndIndex num_and_index) {
  graphCmd.AddDynamicInputRegFunc(func, num_and_index);
  return *this;
}

GraphCommand &GraphCommand::Expect(UnifiedResult unified_result) {
  commonType = unified_result.common_type;
  resultTypeDefined = unified_result.result_type_defined;
  return *this;
}

GraphCommand &GraphCommand::Input() {
  graphCmd.AddInput();
  return *this;
}

GraphCommand &GraphCommand::InputWithMetaInfo(const at::Tensor &input, const string &descName, string &meta) {
  return Input(input, descName);
}

GraphCommand &GraphCommand::Input(const at::Tensor &input, const string &descName,
                                  const c10::optional<aclFormat> &sensitive_format, const string &realData) {
  auto contiguous_input = Contiguous(input);
  if (commonType.has_value() && commonType.value() != contiguous_input.scalar_type()) {
    contiguous_input = NPUNativeFunctions::npu_dtype_cast(contiguous_input, commonType.value());
  }
  graphCmd.AddInput(contiguous_input, descName, realData, sensitive_format);
  return *this;
}

GraphCommand &GraphCommand::InputWithoutContiguous(const at::Tensor &input, const string &descName,
                                                   const string &realData) {
  graphCmd.AddInput(input, descName, realData);
  return *this;
}

GraphCommand &GraphCommand::Input(const c10::IntArrayRef &dimListRef, at::ScalarType toType, CompileType compileType,
                                  const string &realDtype, const string &descName) {
  graphCmd.AddInput(dimListRef, toType);
  return *this;
}

GraphCommand &GraphCommand::Input(const c10::ArrayRef<double> &dimListRef, at::IntArrayRef realShape,
                                  at::ScalarType toType, CompileType compileType, const string &realDtype) {
  TORCH_CHECK(false, "In Graph Mode, DoubleArrayRef Input is not supported");
  return *this;
}

GraphCommand &GraphCommand::Input(const c10::Scalar &input, const at::ScalarType type, CompileType compileType) {
  auto true_type = commonType.has_value() ? commonType.value() : type;
  graphCmd.AddInput(input, true_type, compileType);
  return *this;
}

GraphCommand &GraphCommand::Input(const string &str) {
  const auto length = str.length();
  const uint64_t total_length = length + kStringOffset;
  auto cpu_str_tensor = at::empty({total_length}, at::dtype(at::kByte)).pin_memory();
  uint8_t *cpu_ptr = cpu_str_tensor.data_ptr<uint8_t>();
  const size_t head_size = sizeof(kStringOffset);
  NPU_CHECK_ERROR(aclrtMemcpy(cpu_ptr, head_size, &kStringOffset, head_size, ACL_MEMCPY_HOST_TO_HOST));
  NPU_CHECK_ERROR(aclrtMemcpy(cpu_ptr + head_size, head_size, &length, head_size, ACL_MEMCPY_HOST_TO_HOST));
  NPU_CHECK_ERROR(aclrtMemcpy(cpu_ptr + kStringOffset, length, str.c_str(), length, ACL_MEMCPY_HOST_TO_HOST));

  auto input = at::empty({total_length}, at::dtype(at::kByte).device(c10::DeviceType::PrivateUse1));
  auto cal_stream = c10_npu::getCurrentNPUStream();
  NPU_CHECK_ERROR(c10_npu::queue::LaunchAsyncCopyTask(input.data_ptr(), total_length, cpu_ptr, total_length,
                                                      ACL_MEMCPY_HOST_TO_DEVICE));

  NPU_CHECK_ERROR(THNPUCachingHostAllocator_recordEvent(cpu_str_tensor.data_ptr(), cal_stream));

  graphCmd.AddInput(input, "", kStringDType, c10::nullopt);
  return *this;
}

GraphCommand &GraphCommand::Inputs(const at::TensorList &inputs) {
  for (auto &input : inputs) {
    this->Input(input);
  }
  return *this;
}

GraphCommand &GraphCommand::Output(at::Tensor &output, const string &descName,
                                   const c10::optional<aclFormat> &sensitive_format, const string &realType) {
  if (sensitive_format.has_value() && FormatHelper::GetBaseFormat(output) != sensitive_format.value()) {
    output = NPUNativeFunctions::npu_format_cast(output, sensitive_format.value());
  }
  graphCmd.AddOutput(output, descName, realType, sensitive_format);
  if (!resultTypeDefined && commonType.has_value() && output.scalar_type() != commonType.value()) {
    output = NPUNativeFunctions::npu_dtype_cast(output, commonType.value());
  }
  return *this;
}

void GraphCommand::Run() {
  graphCmd.Run();
  return;
}

at::Tensor GraphCommand::Contiguous(const at::Tensor &input) {
  return NpuUtils::format_contiguous_add_copy_optimize(input);
}

}  // namespace native
}  // namespace at_npu