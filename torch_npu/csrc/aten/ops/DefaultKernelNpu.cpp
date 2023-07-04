#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu {
namespace native {

at::Tensor NPUNativeFunctions::isnan(const at::Tensor& self) {
  return at::native::isnan(self);
}

at::Tensor NPUNativeFunctions::unfold(const at::Tensor& self, int64_t dimension, int64_t size, int64_t step) {
  return at::native::unfold(self, dimension, size, step);
}

at::Tensor& NPUNativeFunctions::tensordot_out(
    const at::Tensor& input1,
    const at::Tensor& input2,
    at::IntArrayRef dims1,
    at::IntArrayRef dims2,
    at::Tensor& result) {
  return at::native::tensordot_out(input1, input2, dims1, dims2, result);
}

} // namespace native
} // namespace at_npu
