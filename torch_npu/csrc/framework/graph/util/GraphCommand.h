#ifndef CSRC_FRAMEWORK_GRAPH_UTIL_GRAPHCOMMAND
#define CSRC_FRAMEWORK_GRAPH_UTIL_GRAPHCOMMAND

#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/framework/utils/NpuUtils.h"
#include "torch_npu/csrc/framework/graph/util/NPUGraph.h"
#include "torch_npu/csrc/framework/graph/util/ATenGeBridge.h"
#include "torch_npu/csrc/framework/graph/scalar/ScalarMemoryOps.h"
#include <ATen/ATen.h>
#include "torch_npu/csrc/framework/graph/construct/GraphConstructor.h"
#include "torch_npu/csrc/framework/OpCommand.h"

namespace at_npu {
namespace native {

class GraphCommand {
 public:
  GraphCommand() = default;
  ~GraphCommand() = default;

  GraphCommand(const GraphCommand &other) = delete;
  GraphCommand(GraphCommand &&other) = delete;
  GraphCommand &operator=(const GraphCommand &) = delete;
  GraphCommand &operator=(GraphCommand &&) = delete;

  GraphCommand &Name(const string &name);

  GraphCommand &DynamicInputReg(DynamicInputRegFunc func, DyNumAndIndex num_and_index);

  GraphCommand &Expect(UnifiedResult unified_result);

  GraphCommand &Input();

  GraphCommand &Input(const at::Tensor &input, const string &descName = "",
                      const c10::optional<aclFormat> &sensitive_format = c10::nullopt, const string &realData = "");

  GraphCommand &InputWithMetaInfo(const at::Tensor &input, const string &descName, string &meta);

  GraphCommand &InputWithoutContiguous(const at::Tensor &input, const string &descName = "",
                                       const string &realData = "");

  GraphCommand &Input(const c10::IntArrayRef &dimListRef, at::ScalarType toType = at::kLong,
                      CompileType compileType = CompileType::MEMORY_HOST_COMPILE_DEPENDENT,
                      const string &realDtype = "", const string &descName = "");

  GraphCommand &Input(const c10::ArrayRef<double> &dimListRef, at::IntArrayRef realShape,
                      at::ScalarType toType = at::kDouble,
                      CompileType compileType = CompileType::MEMORY_HOST_COMPILE_DEPENDENT,
                      const string &realDtype = "");

  GraphCommand &Input(const c10::Scalar &input, const at::ScalarType type,
                      CompileType compileType = CompileType::MEMORY_HOST_COMPILE_INDEPENDENT);

  GraphCommand &Input(const string &str);

  GraphCommand &Inputs(const at::TensorList &inputs);

  GraphCommand &Output(at::Tensor &output, const string &descName = "",
                       const c10::optional<aclFormat> &sensitive_format = c10::nullopt, const string &realType = "");

  // Attr
  template <typename dataType>
  GraphCommand &Attr(const string &name, dataType value) {
    graphCmd.AddAttr<dataType>(name, value);
    return *this;
  }

  // Attr depend on condition
  template <typename dataType>
  GraphCommand &Attr(const string &name, dataType value, bool cond) {
    if (!cond) {
      return *this;
    }
    return Attr(name, value);
  }

  void Run();

 private:
  at::Tensor Contiguous(const at::Tensor &input);
  c10::optional<at::ScalarType> commonType = c10::nullopt;
  bool resultTypeDefined = false;
  GraphCommandImpl graphCmd;
};  // class OpCommand
}  // namespace native
}  // namespace at_npu
#endif