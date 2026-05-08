#ifndef TORCHNPU_TORCH_NPU_CSRC_FRAMEWORK_OP_DISPATCH_CAPTURE_H_
#define TORCHNPU_TORCH_NPU_CSRC_FRAMEWORK_OP_DISPATCH_CAPTURE_H_

#include <Python.h>
#include <cstdint>
#include <string>

#include "torch_npu/csrc/core/npu/NPUMacros.h"
#include "torch_npu/csrc/framework/OpParamMaker.h"

namespace at_npu {
namespace native {

// One captured op entry.
//
// `func` is a copy of the std::function<int()> built by EXEC_NPU_CMD_V1/V2.
// IMPORTANT: the lambda inside calls ReleaseConvertTypes() at the end, so
// each entry is one-shot. Replaying a trace consumes it.
struct OpTraceEntry {
    std::string op_name;
    PROC_FUNC func;
};

// Public API used by:
//   - OpCommand::RunOpApi{,V2,V3} (insertion point)
//   - Python bindings (start/end/replay/discard)
class TORCH_NPU_API OpDispatchCapture {
public:
    // True iff the current thread is inside a capture region.
    // Marked inline-friendly: this is on the hot path of every op dispatch.
    static bool IsCapturing();

    // Begin a new capture on the current thread. Replaces any in-progress
    // capture (which is silently discarded). Calling twice without End is
    // intentional UB for the demo to keep the API minimal.
    static void StartCapture();

    // End the current capture and stash the trace in the global pool.
    // Returns a handle (>0). Returns 0 if no capture was active.
    // After EndCapture the thread is no longer in capture mode.
    static int64_t EndCapture();

    // Append (op_name, func) to the in-progress trace. No-op if not capturing.
    // Called from OpCommand::RunOpApi{,V2,V3}.
    static void RecordEntry(const std::string& op_name, const PROC_FUNC& func);

    // Replay the trace identified by `handle`. Each entry is invoked exactly
    // once in capture order. After replay the trace is consumed and the
    // handle becomes invalid (subsequent Replay/Discard with that handle is a
    // no-op).
    //
    // Returns true on success, false if the handle is unknown / consumed.
    static bool Replay(int64_t handle);

    // Drop the trace without replaying. Safe on already-consumed handles.
    static void Discard(int64_t handle);

    // Number of entries currently in the trace. Returns 0 for unknown handles.
    static size_t TraceSize(int64_t handle);
};

// Python binding entry. Returns a nullptr-terminated array compatible with
// AddPyMethodDefs in InitNpuBindings.cpp.
TORCH_NPU_API PyMethodDef* op_dispatch_capture_functions();

}  // namespace native
}  // namespace at_npu

#endif  // TORCHNPU_TORCH_NPU_CSRC_FRAMEWORK_OP_DISPATCH_CAPTURE_H_
