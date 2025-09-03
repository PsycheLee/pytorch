#ifndef THNP_DYNAMIC_SHAPE_INC
#define THNP_DYNAMIC_SHAPE_INC

#include <torch/csrc/python_headers.h>
#include "torch_npu/csrc/core/npu/NPUMacros.h"

TORCH_NPU_API void THNPDynamicShape_init(PyObject* module);

#endif // THNP_DYNAMIC_SHAPE_INC
