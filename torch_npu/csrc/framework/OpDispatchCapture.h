#ifndef TORCHNPU_TORCH_NPU_CSRC_FRAMEWORK_OP_DISPATCH_CAPTURE_H_
#define TORCHNPU_TORCH_NPU_CSRC_FRAMEWORK_OP_DISPATCH_CAPTURE_H_

#include <Python.h>
#include <cstdint>
#include <string>

#include "torch_npu/csrc/core/npu/NPUMacros.h"
#include "torch_npu/csrc/framework/OpParamMaker.h"

namespace at_npu {
namespace native {

// What kind of trace is being recorded.
//
//   Static  — record the V1 lambda from EXEC_NPU_CMD as-is. shape, strides,
//             data_ptr, executor are all frozen at capture time. Single-shot:
//             the lambda calls ReleaseConvertTypes() at the end, so the trace
//             is consumed on first replay. Largest host-side savings.
//
//   Dynamic — record a replayer thunk built by EXEC_NPU_CMD_CAPTURABLE that
//             holds the original at::Tensor / Scalar / ... by value (Tensor
//             refcount +1, sharing storage). Each replay re-runs CopyTypesV2
//             / ConvertTypesV2 / GetWorkspaceSize / opApiFunc against the
//             *current* state of those tensors, so in-place shape and data
//             changes propagate. Trace is reusable.
enum class CaptureMode : int {
    None    = 0,
    Static  = 1,
    Dynamic = 2,
};

// One captured op entry. The interpretation of `func` depends on the trace's
// mode (see CaptureMode).
struct OpTraceEntry {
    std::string op_name;
    PROC_FUNC func;
};

class TORCH_NPU_API OpDispatchCapture {
public:
    // Mode-aware queries. All are O(1) thread_local reads.
    static bool IsCapturing();          // any non-None mode
    static bool IsCapturingStatic();    // OpCommand::RunOpApi* hook checks this
    static bool IsCapturingDynamic();   // EXEC_NPU_CMD_CAPTURABLE checks this
    static CaptureMode CurrentMode();

    // Begin a capture in `mode`. `mode` must not be None. Calling twice
    // without End on the same thread is rejected by the Python wrapper.
    static void StartCapture(CaptureMode mode);

    // End the current capture and stash the trace in the global pool.
    // Returns a handle (>0). Returns 0 if no capture was active or the trace
    // is empty. After EndCapture the thread is no longer in capture mode.
    static int64_t EndCapture();

    // Static mode: append the original V1 lambda to the in-progress trace.
    static void RecordEntry(const std::string& op_name, const PROC_FUNC& func);

    // Dynamic mode: append a replayer thunk that captures the original op
    // arguments by value and re-executes the full V2 dispatch on each call.
    static void RecordReplayer(const std::string& op_name, PROC_FUNC&& thunk);

    // Replay the trace identified by `handle`.
    //   Static  trace: invokes each lambda once, then consumes the trace
    //                  (handle becomes invalid).
    //   Dynamic trace: invokes each thunk once; trace remains valid for
    //                  subsequent replays.
    //
    // Both paths apply the side effects normally performed by
    // OpCommand::RunOpApi / OpCommandImpl::InnerRunOpApi:
    //   - getRepoStopFlag() check
    //   - SetDeterministic() against the *current* deterministic setting
    //   - GIL release while executing
    //   - per-entry RECORD_FUNCTION
    //   - per-entry OOM retry (NPU_MAX_OP_EXEC_TRY_NUM)
    //   - ASCEND_LAUNCH_BLOCKING per-entry stream sync
    //
    // Returns true on success, false if the handle is unknown or
    // a static trace has already been consumed.
    static bool Replay(int64_t handle);

    // Drop the trace without replaying. Idempotent on consumed/unknown
    // handles.
    static void Discard(int64_t handle);

    // Number of entries currently in the trace. Returns 0 for unknown
    // handles.
    static size_t TraceSize(int64_t handle);
};

// Python binding entry. Returns a nullptr-terminated array compatible with
// AddPyMethodDefs in InitNpuBindings.cpp.
TORCH_NPU_API PyMethodDef* op_dispatch_capture_functions();

}  // namespace native
}  // namespace at_npu

#endif  // TORCHNPU_TORCH_NPU_CSRC_FRAMEWORK_OP_DISPATCH_CAPTURE_H_
