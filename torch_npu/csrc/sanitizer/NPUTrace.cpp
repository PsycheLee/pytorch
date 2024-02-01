#include <c10/util/CallOnce.h>
#include "torch_npu/csrc/sanitizer/NPUTrace.h"

namespace c10_npu {
namespace impl {

std::atomic<const PyCallbackTrigger*> NPUTrace::npuTraceState{nullptr};

bool NPUTrace::haveState{false};

void NPUTrace::set_trace(const PyCallbackTrigger* trace) {
  static c10::once_flag flag;
  c10::call_once(flag, [&]() {
    npuTraceState.store(trace, std::memory_order_release);
    haveState = true;
  });
}

void activateNPUTrace() {
  c10_npu::impl::NPUTrace::set_trace(getPyPyCallbackTrigger());
}

} // namespace impl
} // namespace c10_npu
