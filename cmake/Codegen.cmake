if(NOT Python_EXECUTABLE)
  find_package(Python COMPONENTS Interpreter REQUIRED)
endif()

set(TORCH_NPU_CODEGEN_STAMP "${CMAKE_BINARY_DIR}/torch_npu_codegen.stamp")
string(REGEX MATCH "^([0-9]+)\\.([0-9]+)" _TORCH_NPU_VERSION_MATCH "${TORCH_VERSION}")
if(NOT _TORCH_NPU_VERSION_MATCH)
  message(FATAL_ERROR "TORCH_VERSION must start with '<major>.<minor>', got '${TORCH_VERSION}'")
endif()
set(TORCH_NPU_VERSION_DIR "v${CMAKE_MATCH_1}r${CMAKE_MATCH_2}")

set(TORCH_NPU_GENERATED_ATEN_SRCS
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/ADInplaceOrViewType_0.cpp"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/ADInplaceOrViewType_1.cpp"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/CustomFunctions.cpp"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/CustomRedispatch.cpp"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/CustomRegisterSchema.cpp"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/ForeachRegister.cpp"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/Functions.cpp"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/NestedTensorRegister.cpp"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/QuantizedRegister.cpp"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/RegisterAutogradNPU.cpp"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/RegisterFunctionalization_0.cpp"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/RegisterFunctionalization_1.cpp"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/RegisterNPU.cpp"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/RegisterSparseCsrNPU.cpp"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/RegisterSparseNPU.cpp"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/VariableType_0.cpp"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/python_functions_0.cpp"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/python_functions_1.cpp"
)

set(TORCH_NPU_GENERATED_HEADERS
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/CustomFunctions.h"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/CustomRedispatch.h"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/Functions.h"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/NPUNativeFunctions.h"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/NPUOpApiNativeFunctions.h"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/VariableType.h"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/python_functions.h"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/variable_factories.h"
)

set(TORCH_NPU_GENERATED_EXTRA
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/ADInplaceOrViewTypeEverything.cpp"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/RegisterFunctionalizationEverything.cpp"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/VariableTypeEverything.cpp"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/npu_native_functions_by_codegen.yaml"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/python_functionsEverything.cpp"
  "${PROJECT_SOURCE_DIR}/torch_npu/testing/_npu_testing_utils.py"
  "${PROJECT_SOURCE_DIR}/torch_npu/utils/custom_ops.py"
  "${PROJECT_SOURCE_DIR}/torch_npu/utils/exposed_api.py"
)

set(TORCH_NPU_OP_PLUGIN_GENERATED
  "${PROJECT_SOURCE_DIR}/third_party/op-plugin/op_plugin/AclOpsInterface.h"
  "${PROJECT_SOURCE_DIR}/third_party/op-plugin/op_plugin/OpApiInterface.h"
  "${PROJECT_SOURCE_DIR}/third_party/op-plugin/op_plugin/OpInterface.cpp"
  "${PROJECT_SOURCE_DIR}/third_party/op-plugin/op_plugin/OpInterface.h"
  "${PROJECT_SOURCE_DIR}/third_party/op-plugin/op_plugin/SparseOpsInterface.h"
  "${PROJECT_SOURCE_DIR}/third_party/op-plugin/op_plugin/config/${TORCH_NPU_VERSION_DIR}/derivatives.yaml"
  "${PROJECT_SOURCE_DIR}/third_party/op-plugin/op_plugin/config/${TORCH_NPU_VERSION_DIR}/op_plugin_functions.yaml"
  "${PROJECT_SOURCE_DIR}/third_party/op-plugin/op_plugin/ops/opapi/StructKernelNpuOpApi.cpp"
)

if(EXISTS "${PROJECT_SOURCE_DIR}/third_party/op-plugin/codegen/templates/_op_plugin_docs.py")
  list(APPEND TORCH_NPU_GENERATED_EXTRA
    "${PROJECT_SOURCE_DIR}/torch_npu/_op_plugin_docs.py")
endif()

file(GLOB_RECURSE TORCH_NPU_CODEGEN_PY
  CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/torchnpugen/*.py"
  "${PROJECT_SOURCE_DIR}/third_party/op-plugin/torchnpugen/*.py"
)
list(FILTER TORCH_NPU_CODEGEN_PY EXCLUDE REGEX "^${PROJECT_SOURCE_DIR}/torchnpugen/op_plugin/")

file(GLOB_RECURSE TORCH_NPU_CODEGEN_TEMPLATES
  CONFIGURE_DEPENDS
  "${PROJECT_SOURCE_DIR}/torchnpugen/templates/*"
  "${PROJECT_SOURCE_DIR}/torchnpugen/autograd/templates/*"
  "${PROJECT_SOURCE_DIR}/third_party/op-plugin/torchnpugen/templates/*"
  "${PROJECT_SOURCE_DIR}/third_party/op-plugin/torchnpugen/struct/templates/*"
)
set(TORCH_NPU_CODEGEN_INPUTS
  "${PROJECT_SOURCE_DIR}/generate_code.sh"
  "${PROJECT_SOURCE_DIR}/third_party/op-plugin/gencode.sh"
  "${PROJECT_SOURCE_DIR}/torch_npu/csrc/aten/npu_native_functions.yaml"
  "${PROJECT_SOURCE_DIR}/third_party/op-plugin/op_plugin/config/op_plugin_functions.yaml"
  "${PROJECT_SOURCE_DIR}/third_party/op-plugin/op_plugin/config/derivatives.yaml"
  "${PROJECT_SOURCE_DIR}/third_party/op-plugin/op_plugin/config/deprecated.yaml"
  "${PROJECT_SOURCE_DIR}/third_party/op-plugin/test/unsupported_ops_info_base.yaml"
  ${TORCH_NPU_CODEGEN_PY}
  ${TORCH_NPU_CODEGEN_TEMPLATES}
)
# if(EXISTS "${PROJECT_SOURCE_DIR}/test/unsupported_ops_info.yaml")
#   list(APPEND TORCH_NPU_CODEGEN_INPUTS
#     "${PROJECT_SOURCE_DIR}/test/unsupported_ops_info.yaml")
# endif()
# if(EXISTS "${PROJECT_SOURCE_DIR}/third_party/op-plugin/test/test_${TORCH_NPU_VERSION_DIR}_ops/unsupported_ops_info.yaml")
#   list(APPEND TORCH_NPU_CODEGEN_INPUTS
#     "${PROJECT_SOURCE_DIR}/third_party/op-plugin/test/test_${TORCH_NPU_VERSION_DIR}_ops/unsupported_ops_info.yaml")
# endif()

add_custom_command(
  OUTPUT
    "${TORCH_NPU_CODEGEN_STAMP}"
    ${TORCH_NPU_GENERATED_ATEN_SRCS}
    ${TORCH_NPU_GENERATED_HEADERS}
    ${TORCH_NPU_GENERATED_EXTRA}
    ${TORCH_NPU_OP_PLUGIN_GENERATED}
  COMMAND
    "${CMAKE_COMMAND}" -E env
    "PYTORCH_VERSION=${TORCH_VERSION}"
    bash "${PROJECT_SOURCE_DIR}/generate_code.sh" "${Python_EXECUTABLE}" "${TORCH_VERSION}"
  COMMAND "${CMAKE_COMMAND}" -E touch "${TORCH_NPU_CODEGEN_STAMP}"
  DEPENDS ${TORCH_NPU_CODEGEN_INPUTS}
  WORKING_DIRECTORY "${PROJECT_SOURCE_DIR}"
  COMMENT "Generating torch_npu and op-plugin binding sources"
  VERBATIM
)

add_custom_target(torch_npu_codegen DEPENDS "${TORCH_NPU_CODEGEN_STAMP}")
set_source_files_properties(
  ${TORCH_NPU_GENERATED_ATEN_SRCS}
  "${PROJECT_SOURCE_DIR}/third_party/op-plugin/op_plugin/OpInterface.cpp"
  "${PROJECT_SOURCE_DIR}/third_party/op-plugin/op_plugin/ops/opapi/StructKernelNpuOpApi.cpp"
  PROPERTIES GENERATED TRUE
)
