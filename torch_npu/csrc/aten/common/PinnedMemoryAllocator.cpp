#include <stdexcept>
#include <ATen/Context.h>
#include <ATen/TensorUtils.h>
#include <c10/core/Storage.h>
#include <ATen/ATen.h>
#include <ATen/NativeFunctions.h>
#include <ATen/CPUFunctions.h>
#include <c10/core/TensorImpl.h>

#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/core/npu/CachingHostAllocator.h"

#include <iostream>

namespace at_npu {
namespace native {

bool NPUNativeFunctions::is_pinned(const at::Tensor& self, c10::optional<at::Device> device)
{
    // Only CPU tensors can be pinned
    std::cerr << "PMA is pinned" << std::endl;
    if (!self.is_cpu()) {
        return false;
    }
    std::cerr << "PMA is pinned after" << std::endl;
    return CachingHostAllocator_isPinned(self.storage().mutable_data());
}

at::Tensor NPUNativeFunctions::_pin_memory(const at::Tensor& self, c10::optional<at::Device> device)
{
    std::cerr << "PMA _pin_memory" << std::endl;
    auto allocator = getPinnedMemoryAllocator();
    auto storage = c10::Storage(
        c10::Storage::use_byte_size_t(),
        at::detail::computeStorageNbytes(
            self.sizes(),
            self.strides(),
            self.dtype().itemsize()),
        allocator,
        false);
    auto tensor = at::cpu::empty({0}, self.options()).set_(storage, 0, self.sizes(), self.strides());
    tensor.copy_(self);
    return tensor;
}

} // namespace native
} // namespace at_npu
