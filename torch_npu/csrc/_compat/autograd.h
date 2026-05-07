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

// COMPAT(>= 2.13): grad_fn allocation changed from std::shared_ptr with
//   deleteNode custom deleter to c10::intrusive_ptr with make_intrusive in
//   PyTorch 2.13 (#181782). deleteNode was removed entirely.
// Usage:
//   NPU_GRAD_FN_TYPE(MyBackward) grad_fn;
//   grad_fn = NPU_MAKE_GRAD_FN(MyBackward, ctor_args...);
// CAN REMOVE else branch when MIN_SUPPORTED >= (2, 13)
#if TORCH_NPU_VERSION_GE(2, 13)
#define NPU_GRAD_FN_TYPE(Op) c10::intrusive_ptr<Op>
#define NPU_MAKE_GRAD_FN(Op, ...) c10::make_intrusive<Op>(__VA_ARGS__)
#else
#define NPU_GRAD_FN_TYPE(Op) std::shared_ptr<Op>
#define NPU_MAKE_GRAD_FN(Op, ...) \
    std::shared_ptr<Op>(new Op(__VA_ARGS__), torch::autograd::deleteNode)
#endif
