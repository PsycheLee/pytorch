#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/framework/utils/KernelNpuOutputSize.h"
#include "torch_npu/csrc/framework/utils/NpuUtils.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/framework/graph/util/GraphCommand.h"
#include <third_party/acl/inc/op_proto/split_combination_ops.h>

namespace at_npu {
namespace native {
namespace {
at_npu::native::DynamicInputRegFunc stack_func = [](DyNumAndIndex num_and_index,
                                                    std::string op_name) -> ge::OperatorPtr {
  auto ge_op = std::make_shared<ge::op::Pack>(op_name.c_str());
  ge_op->create_dynamic_input_byindex_x(num_and_index.front().first, num_and_index.front().second);
  return ge_op;
};
}  // namespace

at::Tensor NPUNativeFunctions::ge_data_node(const at::Tensor &self) {
  GraphCommand cmd;
  at::Tensor result = at::empty({}, self.options());
  cmd.Name("Data")
      .Input(self)
      .Output(result)
      .Run();
  return result;
}

//at::Tensor NPUNativeFunctions::ge_data(const at::Scalar &self) {
//  GraphCommand cmd;
//  at::Tensor result = at::empty({}, self.options());
//  cmd.Name("Data")
//      .Input(self)
//      .Output(result)
//      .Run();
//  return result;
//}

at::Tensor NPUNativeFunctions::ge_add(const at::Tensor &self, const at::Tensor &other) {
  GraphCommand cmd;
  at::Tensor result = at::empty({}, self.options());
  cmd.Name("Add")
      .Input(self)
      .Input(other)
      .Output(result)
      .Run();
  return result;
}

at::Tensor NPUNativeFunctions::ge_fill(const at::Tensor &dim, const at::Tensor &value) {
  GraphCommand cmd;
  at::Tensor result = at::empty({}, dim.options());
  cmd.Name("Fill")
      .Input(dim)
      .Input(value)
      .Output(result)
      .Run();
  return result;
}

at::Tensor NPUNativeFunctions::ge_pack(const at::TensorList tensors, int64_t dim) {
  GraphCommand cmd;
  TORCH_CHECK(tensors.size() > 0, "tensors size must greater than 0 when pack.", tensors.size());
  at::Tensor result = at::empty({}, tensors[0].options());
  cmd.Name("Pack").DynamicInputReg(stack_func, {{tensors.size(), 0}});
  for (int i = 0; i < tensors.size(); i++) {
    string inputName = "x" + std::to_string(i);
    cmd.Input(tensors[i], inputName);
  }
  cmd.Output(result)
      .Attr("N", (int64_t)tensors.size())
      .Attr("axis", dim)
      .Run();

  return result;
}
}  // namespace native
}  // namespace at_npu