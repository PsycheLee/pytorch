#pragma once
#include <ATen/Tensor.h>
#include <ATen/ATen.h>
#include <c10/core/Device.h>

namespace torch_npu {
namespace utils {
static constexpr c10::DeviceType NativeDeviceType = c10::DeviceType::XLA;

static bool is_npu(const at::Tensor &tensor) {
  return tensor.is_xla();
}

inline c10::DeviceType get_npu_device_type() {
  return NativeDeviceType;
}

} // namespace utils
} // namespace torch_npu