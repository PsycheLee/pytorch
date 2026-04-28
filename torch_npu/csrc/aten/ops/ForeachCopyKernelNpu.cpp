#include <algorithm>
#include <ATen/native/ForeachUtils.h>
#include <torch/library.h>

namespace at_npu {
namespace native {

namespace {

bool check_foreach_copy_fast_path(at::TensorList self, at::TensorList src)
{
    return at::native::_check_tensors_share_device_and_dtype(
               {self, src}, /*skip_dtype_check=*/true) &&
        std::all_of(src.cbegin(), src.cend(), [&src](const at::Tensor& tensor) -> bool {
            return tensor.dtype() == src[0].dtype();
        }) &&
        std::all_of(self.cbegin(), self.cend(), [&self](const at::Tensor& tensor) -> bool {
            return tensor.dtype() == self[0].dtype();
        }) &&
        at::native::_check_tensors_share_sizes_and_strides({self, src});
}

// Fast path (same checks as CUDA foreach copy fusion eligibility): use async copies — mirrors
// fast path path where work is queued on the device stream and non_blocking is unused.
// Slow path: forward non_blocking verbatim like foreach_tensor_copy_list_kernel_slow_.
void foreach_copy_npu_(at::TensorList self, at::TensorList src, bool non_blocking)
{
    at::native::check_foreach_api_restrictions(self, src);

    const bool use_fast_path = check_foreach_copy_fast_path(self, src);
    for (const auto i : c10::irange(self.size())) {
        const bool local_non_blocking = use_fast_path ? true : non_blocking;
        self[i].copy_(src[i], local_non_blocking);
    }
}

} // namespace

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
    m.impl("_foreach_copy_", TORCH_FN(foreach_copy_npu_));
}

} // namespace native
} // namespace at_npu
