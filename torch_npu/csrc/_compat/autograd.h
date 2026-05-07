#pragma once

#include "torch_npu/csrc/_compat/version.h"
#include <c10/util/intrusive_ptr.h>

// COMPAT(>= 2.13): SavedVariable::unpack parameter changed from
//   std::shared_ptr<Node> to c10::intrusive_ptr<Node> in PyTorch 2.13 (#181782).
// CAN REMOVE else branch when MIN_SUPPORTED >= (2, 13)
#if TORCH_NPU_VERSION_GE(2, 13)
#define NPU_SAVED_FOR_PTR_TYPE c10::intrusive_ptr<Node>
#else
#define NPU_SAVED_FOR_PTR_TYPE std::shared_ptr<Node>
#endif
