#include "torch_npu/csrc/framework/OpDispatchCapture.h"

#include <atomic>
#include <memory>
#include <mutex>
#include <unordered_map>

#include <Python.h>
#include <ATen/record_function.h>

#include "torch_npu/csrc/core/npu/NPUException.h"
#include "torch_npu/csrc/core/npu/NPUStream.h"
#include "torch_npu/csrc/core/npu/interface/AclInterface.h"
#include "torch_npu/csrc/core/npu/register/OptionsManager.h"
#include "torch_npu/csrc/framework/utils/NpuUtils.h"

namespace at_npu {
namespace native {

namespace {

struct OpTrace {
    CaptureMode mode = CaptureMode::None;
    std::vector<OpTraceEntry> entries;
    bool consumed = false;  // only meaningful for single-shot static traces

    // True iff this trace can survive a successful replay and be
    // replayed again.
    //   Dynamic: always re-entrant by construction (each thunk owns
    //            at::Tensor copies and rebuilds the aclTensor pack on
    //            every call).
    //   Static:  re-entrant iff every entry has a cleanup hook attached
    //            — i.e. every op went through the EXEC_NPU_CMD_V1
    //            re-entrant capture branch. Any single-shot entry
    //            (OpCommand-layer fallback, aclop path) drops the whole
    //            trace to single-shot.
    bool IsPersistent() const
    {
        if (entries.empty()) {
            return false;
        }
        if (mode == CaptureMode::Dynamic) {
            return true;
        }
        if (mode == CaptureMode::Static) {
            for (const auto& e : entries) {
                if (!e.cleanup) {
                    return false;
                }
            }
            return true;
        }
        return false;
    }

    // Run cleanup hooks at trace destruction. Each hook releases the
    // ConvertTypes-allocated aclTensor pack and any HugeMem state for one
    // captured op; entries without a cleanup (single-shot static lambdas)
    // already released their own state on first replay.
    ~OpTrace()
    {
        for (auto& e : entries) {
            if (e.cleanup) {
                try {
                    e.cleanup();
                } catch (...) {
                    // Cleanup hooks must not propagate; swallow to avoid
                    // killing the process during destructor unwind.
                }
            }
        }
    }
};

// Per-thread capture state. Each capture region lives on the thread that
// started it; trace handles are pooled in a process-global map.
thread_local CaptureMode g_capture_mode = CaptureMode::None;
thread_local std::unique_ptr<OpTrace> g_current_trace;

// Process-global trace pool.
std::mutex g_pool_mutex;
std::unordered_map<int64_t, std::unique_ptr<OpTrace>> g_pool;
std::atomic<int64_t> g_next_handle{1};

}  // namespace

bool OpDispatchCapture::IsCapturing()
{
    return g_capture_mode != CaptureMode::None;
}

bool OpDispatchCapture::IsCapturingStatic()
{
    return g_capture_mode == CaptureMode::Static;
}

bool OpDispatchCapture::IsCapturingDynamic()
{
    return g_capture_mode == CaptureMode::Dynamic;
}

CaptureMode OpDispatchCapture::CurrentMode()
{
    return g_capture_mode;
}

void OpDispatchCapture::StartCapture(CaptureMode mode)
{
    TORCH_CHECK(mode != CaptureMode::None,
                "OpDispatchCapture::StartCapture: mode must not be None");
    g_current_trace = std::make_unique<OpTrace>();
    g_current_trace->mode = mode;
    g_capture_mode = mode;
}

int64_t OpDispatchCapture::EndCapture()
{
    if (g_capture_mode == CaptureMode::None) {
        return 0;
    }
    g_capture_mode = CaptureMode::None;
    auto trace = std::move(g_current_trace);
    if (!trace || trace->entries.empty()) {
        return 0;
    }
    int64_t handle = g_next_handle.fetch_add(1, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lk(g_pool_mutex);
        g_pool.emplace(handle, std::move(trace));
    }
    return handle;
}

void OpDispatchCapture::RecordEntry(const std::string& op_name, const PROC_FUNC& func)
{
    if (g_capture_mode != CaptureMode::Static || !g_current_trace) {
        return;
    }
    // No cleanup hook — single-shot fallback path.
    g_current_trace->entries.push_back({op_name, func, /*cleanup=*/{}});
}

void OpDispatchCapture::RecordStaticEntry(const std::string& op_name,
                                          PROC_FUNC&& exec,
                                          std::function<void()>&& cleanup)
{
    if (g_capture_mode != CaptureMode::Static || !g_current_trace) {
        return;
    }
    g_current_trace->entries.push_back({op_name, std::move(exec), std::move(cleanup)});
}

void OpDispatchCapture::RecordReplayer(const std::string& op_name, PROC_FUNC&& thunk)
{
    if (g_capture_mode != CaptureMode::Dynamic || !g_current_trace) {
        return;
    }
    // Dynamic thunks are re-entrant by construction; they own captured
    // at::Tensor copies (refcount +1) which are released naturally when
    // the std::function is destroyed. No separate cleanup hook needed.
    g_current_trace->entries.push_back({op_name, std::move(thunk), /*cleanup=*/{}});
}

namespace {

// Run every entry of `trace` once, applying the side effects normally
// performed by OpCommand::RunOpApi / OpCommandImpl::InnerRunOpApi.
//
// Throws on FORCE STOP. Returns true otherwise (entries with non-OOM ACL
// errors abort via OPS_CHECK_ERROR which throws).
bool RunTraceEntries(OpTrace& trace)
{
    auto stream = c10_npu::getCurrentNPUStream();
    if (stream.getRepoStopFlag()) {
        throw std::runtime_error("FORCE STOP." + PTA_ERROR(ErrCode::ACL));
    }
    // Pick up the current deterministic setting (may have been toggled
    // between capture and replay).
    SetDeterministic();

    // Mirror OpCommandImpl::RunOpApi: release GIL so that any internal
    // callback path that needs to grab GIL won't deadlock.
    bool need_release_gil = (PyGILState_Check() != 0);
    PyThreadState* save = need_release_gil ? PyEval_SaveThread() : nullptr;

    try {
        for (auto& entry : trace.entries) {
            if (!entry.func) {
                continue;
            }
            RECORD_FUNCTION(entry.op_name, std::vector<c10::IValue>({}));
            aclError ret;
            int index = 0;
            do {
                ret = static_cast<aclError>(entry.func());
                ++index;
            } while (NpuUtils::IsOomError(ret, index) && index < NPU_MAX_OP_EXEC_TRY_NUM);
            OPS_CHECK_ERROR(ret, entry.op_name.c_str());
            if (c10_npu::option::OptionsManager::CheckBlockingEnable()) {
                NPU_CHECK_ERROR(c10_npu::acl::AclrtSynchronizeStreamWithTimeout(stream));
            }
        }
    } catch (...) {
        if (save) {
            PyEval_RestoreThread(save);
        }
        throw;
    }
    if (save) {
        PyEval_RestoreThread(save);
    }
    return true;
}

}  // namespace

bool OpDispatchCapture::Replay(int64_t handle)
{
    // Persistent traces (dynamic, or static with every entry re-entrant)
    // stay in the pool — the trace is reusable. Single-shot traces
    // (static with any non-re-entrant entry) move out of the pool so the
    // V1 lambdas' captured aclTensors are freed right after replay.
    OpTrace* trace_ptr = nullptr;
    std::unique_ptr<OpTrace> single_shot_consumed;
    {
        std::lock_guard<std::mutex> lk(g_pool_mutex);
        auto it = g_pool.find(handle);
        if (it == g_pool.end() || !it->second) {
            return false;
        }
        if (it->second->IsPersistent()) {
            trace_ptr = it->second.get();
        } else {
            single_shot_consumed = std::move(it->second);
            g_pool.erase(it);
            trace_ptr = single_shot_consumed.get();
        }
    }
    if (!trace_ptr || trace_ptr->consumed) {
        return false;
    }

    bool ok = RunTraceEntries(*trace_ptr);

    if (single_shot_consumed) {
        trace_ptr->consumed = true;  // belt-and-suspenders; trace is about to be destroyed
    }
    return ok;
}

void OpDispatchCapture::Discard(int64_t handle)
{
    std::unique_ptr<OpTrace> trace;
    {
        std::lock_guard<std::mutex> lk(g_pool_mutex);
        auto it = g_pool.find(handle);
        if (it == g_pool.end()) {
            return;
        }
        trace = std::move(it->second);
        g_pool.erase(it);
    }
    // Static traces leak the ConvertTypes-allocated aclTensors held by the
    // lambdas; this is intentional — replay was the path that releases
    // them. Discard is for rare unwanted captures, not a hot path.
    (void)trace;
}

size_t OpDispatchCapture::TraceSize(int64_t handle)
{
    std::lock_guard<std::mutex> lk(g_pool_mutex);
    auto it = g_pool.find(handle);
    if (it == g_pool.end() || !it->second) {
        return 0;
    }
    return it->second->entries.size();
}

bool OpDispatchCapture::IsPersistent(int64_t handle)
{
    std::lock_guard<std::mutex> lk(g_pool_mutex);
    auto it = g_pool.find(handle);
    if (it == g_pool.end() || !it->second) {
        return false;
    }
    return it->second->IsPersistent();
}

// ---------------------------------------------------------------------------
// Python bindings
// ---------------------------------------------------------------------------

namespace {

PyObject* py_start_capture(PyObject* /*self*/, PyObject* arg)
{
    long mode_int = PyLong_AsLong(arg);
    if (PyErr_Occurred()) {
        return nullptr;
    }
    CaptureMode mode;
    switch (mode_int) {
        case static_cast<int>(CaptureMode::Static):
            mode = CaptureMode::Static;
            break;
        case static_cast<int>(CaptureMode::Dynamic):
            mode = CaptureMode::Dynamic;
            break;
        default:
            PyErr_Format(PyExc_ValueError,
                         "_npu_op_capture_start: unknown mode %ld (1=static, 2=dynamic)",
                         mode_int);
            return nullptr;
    }
    OpDispatchCapture::StartCapture(mode);
    Py_RETURN_NONE;
}

PyObject* py_end_capture(PyObject* /*self*/, PyObject* /*noargs*/)
{
    int64_t handle = OpDispatchCapture::EndCapture();
    return PyLong_FromLongLong(handle);
}

PyObject* py_is_capturing(PyObject* /*self*/, PyObject* /*noargs*/)
{
    if (OpDispatchCapture::IsCapturing()) {
        Py_RETURN_TRUE;
    }
    Py_RETURN_FALSE;
}

PyObject* py_current_mode(PyObject* /*self*/, PyObject* /*noargs*/)
{
    return PyLong_FromLong(static_cast<long>(OpDispatchCapture::CurrentMode()));
}

PyObject* py_replay(PyObject* /*self*/, PyObject* arg)
{
    int64_t handle = PyLong_AsLongLong(arg);
    if (PyErr_Occurred()) {
        return nullptr;
    }
    // Convert any C++ exception thrown by Replay into a Python exception.
    // Without this an exception escaping to the Python C API aborts the
    // process — e.g. NPU_CHECK_ERROR throwing inside a captured exec
    // lambda would coredump instead of surfacing as a test failure.
    try {
        bool ok = OpDispatchCapture::Replay(handle);
        if (ok) {
            Py_RETURN_TRUE;
        }
        Py_RETURN_FALSE;
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError,
                        "Unknown C++ exception in _npu_op_capture_replay");
        return nullptr;
    }
}

PyObject* py_discard(PyObject* /*self*/, PyObject* arg)
{
    int64_t handle = PyLong_AsLongLong(arg);
    if (PyErr_Occurred()) {
        return nullptr;
    }
    try {
        OpDispatchCapture::Discard(handle);
    } catch (const std::exception& e) {
        PyErr_SetString(PyExc_RuntimeError, e.what());
        return nullptr;
    } catch (...) {
        PyErr_SetString(PyExc_RuntimeError,
                        "Unknown C++ exception in _npu_op_capture_discard");
        return nullptr;
    }
    Py_RETURN_NONE;
}

PyObject* py_trace_size(PyObject* /*self*/, PyObject* arg)
{
    int64_t handle = PyLong_AsLongLong(arg);
    if (PyErr_Occurred()) {
        return nullptr;
    }
    size_t size = OpDispatchCapture::TraceSize(handle);
    return PyLong_FromSize_t(size);
}

PyObject* py_is_persistent(PyObject* /*self*/, PyObject* arg)
{
    int64_t handle = PyLong_AsLongLong(arg);
    if (PyErr_Occurred()) {
        return nullptr;
    }
    if (OpDispatchCapture::IsPersistent(handle)) {
        Py_RETURN_TRUE;
    }
    Py_RETURN_FALSE;
}

PyMethodDef g_methods[] = {
    {"_npu_op_capture_start",         (PyCFunction)py_start_capture, METH_O,      nullptr},
    {"_npu_op_capture_end",           (PyCFunction)py_end_capture,   METH_NOARGS, nullptr},
    {"_npu_op_capture_is_active",     (PyCFunction)py_is_capturing,  METH_NOARGS, nullptr},
    {"_npu_op_capture_mode",          (PyCFunction)py_current_mode,  METH_NOARGS, nullptr},
    {"_npu_op_capture_replay",        (PyCFunction)py_replay,        METH_O,      nullptr},
    {"_npu_op_capture_discard",       (PyCFunction)py_discard,       METH_O,      nullptr},
    {"_npu_op_capture_size",          (PyCFunction)py_trace_size,    METH_O,      nullptr},
    {"_npu_op_capture_is_persistent", (PyCFunction)py_is_persistent, METH_O,      nullptr},
    {nullptr, nullptr, 0, nullptr},
};

}  // namespace

PyMethodDef* op_dispatch_capture_functions()
{
    return g_methods;
}

}  // namespace native
}  // namespace at_npu
