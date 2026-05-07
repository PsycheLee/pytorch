#pragma once

#include "torch_npu/csrc/_compat/version.h"
#include <c10/core/ScalarType.h>

// COMPAT(>= 2.13): c10::getDtypeNames() return type changed from
//   std::pair<std::string, std::string> to std::pair<std::string_view, std::string_view>
//   in PyTorch 2.13 (#177296).
// CAN REMOVE else branch when MIN_SUPPORTED >= (2, 13)
#if TORCH_NPU_VERSION_GE(2, 13)
#define NPU_DTYPE_NAME_TYPE std::string_view
#else
#define NPU_DTYPE_NAME_TYPE std::string
#endif
