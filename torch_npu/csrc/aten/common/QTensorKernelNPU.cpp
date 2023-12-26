#include <ATen/ATen.h>
#include <ATen/ops/quantize_per_tensor.h>
#include <torch/library.h>

namespace at_npu {
namespace native {

at::Tensor q_per_channel_zero_points(const at::Tensor& self)
{
    at::Tensor result = at::native::q_per_channel_zero_points(self);
    return result.to(at::Device(at::kPrivateUse1));
}

TORCH_LIBRARY_IMPL(aten, QuantizedPrivateUse1, m) {
    m.impl("q_scale", TORCH_FN(at::native::q_scale_quant));
    m.impl("q_per_channel_scales", TORCH_FN(at::native::q_per_channel_scales));
    m.impl("q_zero_point", TORCH_FN(at::native::q_zero_point_quant));
    m.impl("q_per_channel_zero_points", TORCH_FN(q_per_channel_zero_points));
    m.impl("q_per_channel_axis", TORCH_FN(at::native::q_per_channel_axis));
    m.impl("qscheme", TORCH_FN(at::native::qscheme_quant));
};

} // namespace native
} // namespace at_npu