#pragma once

#include <c10/util/intrusive_ptr.h>
#include <pybind11/pybind11.h>

namespace torch_npu {
namespace distributed {

template <typename T>
class IntrusivePtrNoGilDestructor;

} // namespace distributed
} // namespace torch_npu

PYBIND11_DECLARE_HOLDER_TYPE(T, torch_npu::distributed::IntrusivePtrNoGilDestructor<T>, true);
