#pragma once

#include <c10/core/Device.h>
#include <c10/core/Layout.h>
#include <c10/core/MemoryFormat.h>
#include <c10/core/SymIntArrayRef.h>
#include <c10/macros/Export.h>
#include <c10/util/ArrayRef.h>
#include <c10/util/intrusive_ptr.h>
#include <c10/util/python_stub.h>
#include <string>
#include <vector>

// Forward declarations

namespace c10 {
struct IValue;
class OperatorHandle;
struct TensorImpl;
} // namespace c10

namespace torch {
namespace jit {
using Stack = std::vector<c10::IValue>;
}
} // namespace torch

// Actual implementation

namespace c10_npu {
namespace impl {

struct PyCallbackTrigger;

struct PyCallbackTriggerVTable {
  // Report the name of this interpreter
  virtual std::string name() const = 0;
  virtual ~PyCallbackTriggerVTable() = default;
  virtual void trace_npu_event_creation(uintptr_t event) const = 0;
  virtual void trace_npu_event_deletion(uintptr_t event) const = 0;
  virtual void trace_npu_event_record(uintptr_t event, uintptr_t stream)
      const = 0;
  virtual void trace_npu_event_wait(uintptr_t event, uintptr_t stream)
      const = 0;
  virtual void trace_npu_memory_allocation(uintptr_t ptr) const = 0;
  virtual void trace_npu_memory_deallocation(uintptr_t ptr) const = 0;
  virtual void trace_npu_stream_creation(uintptr_t stream) const = 0;
  virtual void trace_npu_device_synchronization() const = 0;
  virtual void trace_npu_stream_synchronization(uintptr_t stream) const = 0;
  virtual void trace_npu_event_synchronization(uintptr_t event) const = 0;
};

struct PyCallbackTrigger {
  const PyCallbackTriggerVTable* vtable_;

  PyCallbackTrigger(const PyCallbackTriggerVTable* vtable) : vtable_(vtable){};

  const PyCallbackTriggerVTable& operator*() const noexcept {
    return *vtable_;
  }
  const PyCallbackTriggerVTable* operator->() const noexcept {
    return vtable_;
  }
};

PyCallbackTrigger* getPyPyCallbackTrigger();

} // namespace impl
} // namespace c10_npu
