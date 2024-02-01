#pragma once

#include "torch_npu/csrc/core/npu/NPUMacros.h"
#include "torch_npu/csrc/sanitizer/PyCallbackTrigger.h"

namespace c10_npu {
namespace impl {

struct NPUTrace {
  // On the x86 architecture the atomic operations are lock-less.
  static std::atomic<const PyCallbackTrigger*> npuTraceState;

  // When PyTorch migrates to C++20, this should be changed to an atomic flag.
  // Currently, the access to this variable is not synchronized, on the basis
  // that it will only be flipped once and by the first interpreter that
  // accesses it.
  static bool haveState;

  // This function will only register the first interpreter that tries to invoke
  // it. For all of the next ones it will be a no-op.
  static void set_trace(const PyCallbackTrigger*);

  static const PyCallbackTrigger* get_trace() {
    if (!haveState)
      return nullptr;
    return npuTraceState.load(std::memory_order_acquire);
  }
};

TORCH_NPU_API void activateNPUTrace();

} // namespace impl
} // namespace c10
