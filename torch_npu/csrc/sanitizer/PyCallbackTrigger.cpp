#include <ATen/core/PythonFallbackKernel.h>
#include <ATen/core/PythonOpRegistrationTrampoline.h>
#include <torch/csrc/THP.h>
#include <torch/csrc/autograd/generated/VariableType.h>
#include <torch/csrc/utils/python_arg_parser.h>
#include <torch/csrc/utils/python_dispatch.h>

#include <string>

#include "torch_npu/csrc/sanitizer/PyCallbackTrigger.h"

using namespace torch;
using namespace at;
using namespace c10;
using namespace c10_npu;

namespace {

// NB: This is a macro and not a template function (like it was before)
// because passing in constexpr char* as template argument breaks some
// versions of MSVC that are being used internally at Meta.
// MSVC 14.16.27023 (vs2017_15.9)
#define CONCRETE_TRACE_NPU(func_name, ...)                           \
  at::impl::MaybeSetTLSOnEntryGuard guard;                            \
  if (Py_IsInitialized()) {                                           \
    pybind11::gil_scoped_acquire gil;                                 \
    try {                                                             \
      py::module mod = py::module::import("torch_npu.utils._npu_trace"); \
      py::object hook = mod.attr(func_name).attr("fire_callbacks");   \
      hook(__VA_ARGS__);                                              \
    } catch (const std::exception& e) {                               \
      LOG(ERROR) << "NPU trace hook execution failed: " << e.what(); \
    }                                                                 \
  }

struct SanitizerPyCallbackTriggerVTable final
    : public c10_npu::impl::PyCallbackTriggerVTable {
  std::string name() const override;

  void trace_npu_event_creation(uintptr_t event) const override {
    CONCRETE_TRACE_NPU("NPUEventCreationCallbacks", event);
  }
  void trace_npu_event_deletion(uintptr_t event) const override {
    CONCRETE_TRACE_NPU("NPUEventDeletionCallbacks", event);
  }
  void trace_npu_event_record(uintptr_t event, uintptr_t stream)
      const override {
    CONCRETE_TRACE_NPU("NPUEventRecordCallbacks", event, stream);
  }
  void trace_npu_event_wait(uintptr_t event, uintptr_t stream) const override {
    CONCRETE_TRACE_NPU("NPUEventWaitCallbacks", event, stream);
  }
  void trace_npu_memory_allocation(uintptr_t ptr) const override {
    CONCRETE_TRACE_NPU("NPUMemoryAllocationCallbacks", ptr);
  }
  void trace_npu_memory_deallocation(uintptr_t ptr) const override {
    CONCRETE_TRACE_NPU("NPUMemoryDeallocationCallbacks", ptr);
  }
  void trace_npu_stream_creation(uintptr_t stream) const override {
    CONCRETE_TRACE_NPU("NPUStreamCreationCallbacks", stream);
  }
  void trace_npu_device_synchronization() const override {
    CONCRETE_TRACE_NPU("NPUDeviceSynchronizationCallbacks");
  }
  void trace_npu_stream_synchronization(uintptr_t stream) const override {
    CONCRETE_TRACE_NPU("NPUStreamSynchronizationCallbacks", stream);
  }
  void trace_npu_event_synchronization(uintptr_t event) const override {
    CONCRETE_TRACE_NPU("NPUEventSynchronizationCallbacks", event);
  }

  static SanitizerPyCallbackTriggerVTable* instance() {
    static SanitizerPyCallbackTriggerVTable s;
    return &s;
  }
};
} // anonymous namespace

std::string SanitizerPyCallbackTriggerVTable::name() const {
  return "<sanitizer callback trigger>";
}

namespace c10_npu {
namespace impl {

PyCallbackTrigger* getPyPyCallbackTrigger() {
  return new PyCallbackTrigger(SanitizerPyCallbackTriggerVTable::instance());
}

} // namespace impl
} // namespace c10_npu
