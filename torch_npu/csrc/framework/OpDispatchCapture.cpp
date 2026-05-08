#include "torch_npu/csrc/framework/OpDispatchCapture.h"

#include <atomic>
#include <memory>
#include <mutex>
#include <unordered_map>

#include <Python.h>

namespace at_npu {
namespace native {

namespace {

struct OpTrace {
    std::vector<OpTraceEntry> entries;
    bool consumed = false;
};

// thread-local "am I capturing?" flag and current buffer.
// Each capture region lives on the thread that started it; trace handles are
// pooled in a process-global map keyed by a monotonic id.
thread_local bool g_is_capturing = false;
thread_local std::unique_ptr<OpTrace> g_current_trace;

// Process-global trace pool.
std::mutex g_pool_mutex;
std::unordered_map<int64_t, std::unique_ptr<OpTrace>> g_pool;
std::atomic<int64_t> g_next_handle{1};

}  // namespace

bool OpDispatchCapture::IsCapturing()
{
    return g_is_capturing;
}

void OpDispatchCapture::StartCapture()
{
    g_current_trace = std::make_unique<OpTrace>();
    g_is_capturing = true;
}

int64_t OpDispatchCapture::EndCapture()
{
    if (!g_is_capturing) {
        return 0;
    }
    g_is_capturing = false;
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
    if (!g_is_capturing || !g_current_trace) {
        return;
    }
    g_current_trace->entries.push_back({op_name, func});
}

bool OpDispatchCapture::Replay(int64_t handle)
{
    std::unique_ptr<OpTrace> trace;
    {
        std::lock_guard<std::mutex> lk(g_pool_mutex);
        auto it = g_pool.find(handle);
        if (it == g_pool.end()) {
            return false;
        }
        trace = std::move(it->second);
        g_pool.erase(it);
    }
    if (!trace || trace->consumed) {
        return false;
    }
    trace->consumed = true;
    // Direct invocation: bypasses dispatcher / Python / codegen / EXEC_NPU_CMD
    // host preparation. Each lambda still does its own ACL launch + (in V1)
    // ReleaseConvertTypes at the end, which is why a trace is single-shot.
    for (auto& entry : trace->entries) {
        if (entry.func) {
            entry.func();
        }
    }
    return true;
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
    // Without invoking the captured lambdas, ConvertTypes-allocated aclTensors
    // are leaked. Acceptable for the demo: caller is expected to either Replay
    // (which releases them) or Discard rare unwanted traces.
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

PyObject* py_start_capture(PyObject* /*self*/, PyObject* /*noargs*/)
{
    OpDispatchCapture::StartCapture();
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
    {"_npu_op_capture_start",     (PyCFunction)py_start_capture, METH_NOARGS, nullptr},
    {"_npu_op_capture_end",       (PyCFunction)py_end_capture,   METH_NOARGS, nullptr},
    {"_npu_op_capture_is_active", (PyCFunction)py_is_capturing,  METH_NOARGS, nullptr},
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
