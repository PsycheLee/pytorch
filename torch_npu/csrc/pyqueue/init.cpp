#include <torch/csrc/python_headers.h>

#include <c10/core/DeviceType.h>
#include <torch/csrc/Exceptions.h>
#include <torch/csrc/utils/pybind.h>

#include "torch_npu/csrc/pyqueue/init.h"
#include "torch_npu/csrc/pyqueue/pyqueue_eval_frame.h"

namespace torch_npu {
namespace pyqueue {

// pyqueue methods on torch._C
static PyMethodDef methods[] = { // NOLINT
    {"enable_pyqueue", enable_pyqueue, METH_NOARGS, nullptr},
    {"disable_pyqueue", disable_pyqueue, METH_NOARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}};

PyMethodDef* pyqueue_functions()
{
    return methods;
}

} // namespace pyqueue
} // namespace torch_npu
