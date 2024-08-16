#ifndef PYQUEUE_INIT_H
#define PYQUEUE_INIT_H

#include "torch_npu/csrc/core/npu/NPUMacros.h"

namespace torch_npu {
namespace pyqueue {

TORCH_NPU_API PyMethodDef* pyqueue_functions();

} // namespace pyqueue
} // namespace torch_npu

#endif // PYQUEUE_INIT_H
