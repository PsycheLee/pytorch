#include "torch_npu/csrc/core/npu/NPUGuard.h"

namespace c10_npu {

void NPUGuard::set_device(c10::Device device)
{
    guard_.set_device(device);
}

void NPUGuard::reset_device(c10::Device device)
{
    guard_.reset_device(device);
}

void NPUGuard::set_index(c10::DeviceIndex device_index)
{
    guard_.set_index(device_index);
}

c10::Device NPUGuard::original_device() const
{
    return guard_.original_device();
}

c10::Device NPUGuard::current_device() const
{
    return guard_.current_device();
}

} // namespace c10_npu