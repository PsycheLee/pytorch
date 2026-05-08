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
    bool consumed = false;  // only meaningful for Static traces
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
    g_current_trace->entries.push_back({op_name, func});
}

void OpDispatchCapture::RecordReplayer(const std::string& op_name, PROC_FUNC&& thunk)
{
    if (g_capture_mode != CaptureMode::Dynamic || !g_current_trace) {
        return;
    }
    g_current_trace->entries.push_back({op_name, std::move(thunk)});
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
    // For Static traces we transfer ownership out of the pool so the trace
    // is destroyed (and the V1 lambdas' captured aclTensors freed) right
    // after replay. For Dynamic traces we keep ownership in the pool so
    // subsequent replays can reuse the thunks.
    OpTrace* trace_ptr = nullptr;
    std::unique_ptr<OpTrace> static_consumed;
    {
        std::lock_guard<std::mutex> lk(g_pool_mutex);
        auto it = g_pool.find(handle);
        if (it == g_pool.end() || !it->second) {
            return false;
        }
        if (it->second->mode == CaptureMode::Static) {
            static_consumed = std::move(it->second);
            g_pool.erase(it);
            trace_ptr = static_consumed.get();
        } else {
            trace_ptr = it->second.get();
        }
    }
    if (!trace_ptr || trace_ptr->consumed) {
        return false;
    }

    bool ok = RunTraceEntries(*trace_ptr);

    if (trace_ptr->mode == CaptureMode::Static) {
        trace_ptr->consumed = true;  // safety: guard against handle re-use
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
    bool ok = OpDispatchCapture::Replay(handle);
    if (ok) {
        Py_RETURN_TRUE;
    }
    Py_RETURN_FALSE;
}

PyObject* py_discard(PyObject* /*self*/, PyObject* arg)
{
    int64_t handle = PyLong_AsLongLong(arg);
    if (PyErr_Occurred()) {
        return nullptr;
    }
    OpDispatchCapture::Discard(handle);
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

PyMethodDef g_methods[] = {
    {"_npu_op_capture_start",     (PyCFunction)py_start_capture, METH_O,      nullptr},
    {"_npu_op_capture_end",       (PyCFunction)py_end_capture,   METH_NOARGS, nullptr},
    {"_npu_op_capture_is_active", (PyCFunction)py_is_capturing,  METH_NOARGS, nullptr},
    {"_npu_op_capture_mode",      (PyCFunction)py_current_mode,  METH_NOARGS, nullptr},
    {"_npu_op_capture_replay",    (PyCFunction)py_replay,        METH_O,      nullptr},
    {"_npu_op_capture_discard",   (PyCFunction)py_discard,       METH_O,      nullptr},
    {"_npu_op_capture_size",      (PyCFunction)py_trace_size,    METH_O,      nullptr},
    {nullptr, nullptr, 0, nullptr},
};

}  // namespace

PyMethodDef* op_dispatch_capture_functions()
{
    return g_methods;
}

}  // namespace native
}  // namespace at_npu
