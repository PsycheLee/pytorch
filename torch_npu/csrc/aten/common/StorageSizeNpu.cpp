#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/framework/StorageDescHelper.h"

namespace at_npu {
namespace native {

int64_t NPUNativeFunctions::get_storage_size(const at::Tensor& self) {
  auto sizes = torch_npu::TensorDescHelper::get_tensor_desc(self).storage_sizes_;
  int64_t n = 1;
  for (auto s : sizes) {
      n *= s;
  }
  return n;
}

} // namespace native
} // namespace at_npu
