#include "torch_npu/csrc/profiler/profiler_python.h"
#include "torch_npu/csrc/profiler/containers.h"

#include <memory>
#include <unordered_map>

#include <Python.h>
#include <frameobject.h>

#include "torch_npu/csrc/profiler/npu_profiler.h"
#include "torch_npu/csrc/profiler/profiler_mgr.h"
#include "torch_npu/csrc/core/npu/npu_log.h"
#include "torch_npu/csrc/toolkit/profiler/common/utils.h"

#include <c10/util/hash.h>
#include <ATen/record_function.h>
#include <torch/csrc/utils/python_strings.h>
#include <torch/csrc/utils/pybind.h>

namespace torch_npu {
namespace profiler {
namespace python_tracer {

const std::string EXIT_EVENT_DESC = "__torch_npu_profiler_python_tracer_exit";
const size_t EXIT_EVENT_HASH_ID = c10::get_hash(EXIT_EVENT_DESC);
const std::string MODULE_NAME_DELIMITER = "######";
constexpr size_t BLOCK_SIZE = 1024;

std::string trimPrefix(std::string s)
{
    static std::vector<std::string> prefixes = py::module::import("torch.profiler.python_tracer")
        .attr("_prefix_regex")().cast<std::vector<std::string>>();
    for (const auto& p : prefixes) {
        if (s.compare(0, p.size(), p) == 0) {
            s.erase(0, p.size());
            return s;
        }
    }
    return s;
}

struct TraceContext {
    PyObject_HEAD
    PyThreadState* thread_state_;
};

static PyTypeObject TraceContextType = {
    PyVarObject_HEAD_INIT(nullptr, 0)
    "TraceContext",             /* tp_name */
    sizeof(TraceContext),       /* tp_basicsize */
    0,                          /* tp_itemsize */
    nullptr,                    /* tp_dealloc */
    0,                          /* tp_vectorcall_offset */  // NOLINT: modernize-use-nullptr
    nullptr,                    /* tp_getattr */
    nullptr,                    /* tp_setattr */
    nullptr,                    /* tp_reserved */
    nullptr,                    /* tp_repr */
    nullptr,                    /* tp_as_number */
    nullptr,                    /* tp_as_sequence */
    nullptr,                    /* tp_as_mapping */
    nullptr,                    /* tp_hash  */
    nullptr,                    /* tp_call */
    nullptr,                    /* tp_str */
    nullptr,                    /* tp_getattro */
    nullptr,                    /* tp_setattro */
    nullptr,                    /* tp_as_buffer */
    Py_TPFLAGS_DEFAULT,         /* tp_flags */
    "Python tracer TLS",        /* tp_doc */
    nullptr,                    /* tp_traverse */
    nullptr,                    /* tp_clear */
    nullptr,                    /* tp_richcompare */
    0,                          /* tp_weaklistoffset */
    nullptr,                    /* tp_iter */
    nullptr,                    /* tp_iternext */
    nullptr,                    /* tp_methods */
    nullptr,                    /* tp_members */
    nullptr,                    /* tp_getset */
    nullptr,                    /* tp_base */
    nullptr,                    /* tp_dict */
    nullptr,                    /* tp_descr_get */
    nullptr,                    /* tp_descr_set */
    0,                          /* tp_dictoffset */
    nullptr,                    /* tp_init */
    nullptr,                    /* tp_alloc */
    PyType_GenericNew,          /* tp_new */
    nullptr                     /* tp_free */
};

struct PyCallInfo {
    PyCallInfo() = default;
    PyCallInfo(PyFrameObject* frame) : line_no_(PyFrame_GetLineNumber(frame))
    {
        auto f_code = frame->f_code;
        file_name_ = THPUtils_unpackStringView(f_code->co_filename).data();
        func_name_ = THPUtils_unpackStringView(f_code->co_name).data();
    }

    size_t get_hash_id()
    {
        return c10::get_hash(line_no_, file_name_, func_name_);
    }

    std::string get_name()
    {
        std::stringstream name_stream;
        name_stream << file_name_ << "(" << line_no_ << "): " << func_name_;
        return name_stream.str();
    }

    const char* file_name_{nullptr};
    const char* func_name_{nullptr};
    int line_no_{0};
};

struct ModuleInfo {
    ModuleInfo(PyObject* mod_class) : moudle_id_(reinterpret_cast<uintptr_t>(mod_class))
    {
        auto py_class_name = py::handle(mod_class).attr("__class__").attr("__name__");
        module_name_ = at::StringView(py::str(py_class_name));
    }

    size_t get_hash_id()
    {
        return c10::get_hash(moudle_id_, module_name_.str());
    }

    std::string get_name()
    {
        std::stringstream name_stream;
        name_stream << module_name_ << MODULE_NAME_DELIMITER << moudle_id_;
        return name_stream.str();
    }

    at::StringView module_name_;
    uintptr_t moudle_id_{0};
};

enum class TraceTag {
    kPy_Call = 0,
    kPy_Return,
    kC_Call,
    kC_Return
};

struct RawEvent {
    RawEvent() = default;
    RawEvent(TraceTag tag, size_t key)
        : tag_(tag),
          key_(key),
          t_(torch_npu::toolkit::profiler::Utils::GetClockTime()) {}
    
    RawEvent(const RawEvent&) = default;
    RawEvent& operator=(const RawEvent&) = default;

    TraceTag tag_{};
    size_t key_{0};
    uint64_t t_{0};

    uint8_t tag() const
    {
        return static_cast<uint8_t>(tag_);
    }
};

void reportPythonTracerHashDataToNpuProfiler(size_t key, const std::string& value)
{
    ProfilerMgr::GetInstance()->UploadTraceData(
        std::make_unique<torch_npu::toolkit::profiler::PythonTracerHashData>(
            key, value
        )
    );
}

constexpr size_t max_py_threads = std::numeric_limits<uint8_t>::max() + 1;

class PythonTracer final {
public:
    static void call(Command c);
    static int pyProfileFn(
        PyObject* obj,
        PyFrameObject* frame,
        int what,
        PyObject* arg);

private:
    PythonTracer();
    static PythonTracer& singleton();

    void start(size_t max_threads = max_py_threads);
    void stop();
    void clear();
    void recordPyCall(TraceContext* ctx, PyFrameObject* frame);
    void recordCCall(TraceContext* ctx, PyFrameObject* frame, PyObject* arg);
    void recordReturn(TraceContext* ctx, PyFrameObject* frame, TraceTag tag);
    void trackModule(size_t idx, PyFrameObject* frame);
    void dumpTraceData();

    bool active_{false};
    PyObject* module_call_code_{nullptr};
    std::vector<TraceContext*> trace_contexts_;
    std::unordered_map<size_t, PyCallInfo> py_call_cache_;
    std::unordered_map<size_t, at::StringView> pyc_call_cache_;
    std::unordered_map<size_t, ModuleInfo> module_info_cache_;
    std::unordered_map<size_t, size_t> module_call_idx_map_;
    AppendOnlyList<RawEvent, BLOCK_SIZE> events_;
};

PythonTracer& PythonTracer::singleton()
{
    static PythonTracer singleton_;
    return singleton_;
}

PythonTracer::PythonTracer() : active_(false)
{
    pybind11::gil_scoped_acquire gil;
    module_call_code_ = py::module::import("torch.nn")
        .attr("Module")
        .attr("__call__")
        .attr("__code__")
        .ptr();
}

void PythonTracer::start(size_t max_threads)
{
    TORCH_CHECK(!active_, "PythonTracer is already active", PROF_ERROR(ErrCode::INTERNAL));
    TORCH_CHECK(!trace_contexts_.size(), "PythonTracer should not have active contexts", PROF_ERROR(ErrCode::PARAM));
    TORCH_CHECK(max_threads > 0, "max_threads must be positive, got ", max_threads, PROF_ERROR(ErrCode::VALUE));
    TORCH_CHECK(max_threads <= max_py_threads, "max_threads must be less equal to ", max_py_threads, PROF_ERROR(ErrCode::VALUE));

    pybind11::gil_scoped_acquire gil;

    std::vector<PyThreadState*> thread_states { PyThreadState_Get() };
    if (max_threads > 1) {
        auto thread_state = thread_states[0];
        while (thread_state != nullptr) {
            if (thread_state != thread_states[0]) {
                thread_states.push_back(thread_state);
            }
            thread_state = PyThreadState_Next(thread_state);
        }
        if (thread_states.size() > max_threads) {
            ASCEND_LOGW("Warning: can only trace %zu thread. %zu are currently active.", max_threads, thread_states.size());
            thread_states.resize(max_threads);
        }
    }

    const size_t STACK_MAX_DEPTH = 128;
    for (const auto i : c10::irange(thread_states.size())) {
        PyThreadState* thread_state = thread_states[i];
        PyThreadState_Swap(thread_state);
        auto ctx = (TraceContext*) TraceContextType.tp_alloc(&TraceContextType, 0);
        ctx->thread_state_ = thread_state;
        trace_contexts_.push_back(ctx);
        std::vector<PyFrameObject*> current_stack;
        auto frame = PyEval_GetFrame();
        size_t depth = 0;  // Make sure we can't infinite loop.
        while (frame != nullptr && depth <= STACK_MAX_DEPTH) {
            current_stack.push_back(frame);
            frame = frame->f_back;
            ++depth;
        }
        for (auto it = current_stack.rbegin(); it != current_stack.rend(); it++) {
            recordPyCall(ctx, *it);
        }
        PyEval_SetProfile(PythonTracer::pyProfileFn, (PyObject*)ctx);
    }
    PyThreadState_Swap(thread_states[0]);
    active_ = true;
}

void PythonTracer::stop()
{
    TORCH_INTERNAL_ASSERT(active_, "PythonTracer is not running.")

    pybind11::gil_scoped_acquire gil;

    PyThreadState* initial_thread_state = PyThreadState_Get();
    for (const auto i : trace_contexts_) {
        PyThreadState_Swap(i->thread_state_);
        PyEval_SetProfile(nullptr, nullptr);
    }
    PyThreadState_Swap(initial_thread_state);
    active_ = false;
    dumpTraceData();
}

void PythonTracer::clear()
{
    TORCH_CHECK(!active_, "Cannot clear state while PythonTracer is active.", PROF_ERROR(ErrCode::INTERNAL));
    for (auto i : trace_contexts_) {
        Py_DECREF((PyObject*) i);
    }
    trace_contexts_.clear();
    py_call_cache_.clear();
    pyc_call_cache_.clear();
    module_info_cache_.clear();
    module_call_idx_map_.clear();
    events_.clear();
}

void PythonTracer::dumpTraceData()
{
    auto pid = torch_npu::toolkit::profiler::Utils::GetPid();
    auto tid = torch_npu::toolkit::profiler::Utils::GetTid();
    size_t idx = 0;
    for (auto it = events_.begin(); it != events_.end(); ++it) {
        uint64_t key = it->key_;
        auto module_call_it = module_call_idx_map_.find(idx);
        if (module_call_it != module_call_idx_map_.end()) {
            key = module_call_it->second;
        }
        ProfilerMgr::GetInstance()->UploadTraceData(
            std::make_unique<torch_npu::toolkit::profiler::PythonFuncCallData>(
                it->t_, tid, pid, key, it->tag()
            )
        );
        ++idx;
    }
    for (auto& item : py_call_cache_) {
        reportPythonTracerHashDataToNpuProfiler(item.first, trimPrefix(item.second.get_name()));
    }
    for (auto& item : pyc_call_cache_) {
        reportPythonTracerHashDataToNpuProfiler(item.first, std::string(item.second.str()));
    }
    for (auto& item : module_info_cache_) {
        reportPythonTracerHashDataToNpuProfiler(item.first, item.second.get_name());
    }
    reportPythonTracerHashDataToNpuProfiler(EXIT_EVENT_HASH_ID, EXIT_EVENT_DESC);
}

void PythonTracer::recordPyCall(TraceContext* ctx, PyFrameObject* frame)
{
    auto call_info = PyCallInfo(frame);
    auto hash_id = call_info.get_hash_id();
    if (py_call_cache_.find(hash_id) == py_call_cache_.end()) {
        py_call_cache_.insert({hash_id, call_info});
    }
    events_.emplace_back(TraceTag::kPy_Call, hash_id);
    trackModule(events_.size() - 1, frame);
}

void PythonTracer::recordCCall(TraceContext* ctx, PyFrameObject* frame, PyObject* arg)
{
    auto call_info = at::StringView(py::repr(arg));
    auto hash_id = c10::get_hash(call_info.str());
    if (pyc_call_cache_.find(hash_id) == pyc_call_cache_.end()) {
        pyc_call_cache_.insert({hash_id, call_info});
    }
    events_.emplace_back(TraceTag::kC_Call, hash_id);
}

void PythonTracer::recordReturn(TraceContext* ctx, PyFrameObject* frame, TraceTag tag)
{
    events_.emplace_back(tag, EXIT_EVENT_HASH_ID);
}

void PythonTracer::trackModule(size_t idx, PyFrameObject* frame)
{
    auto f_code = (PyObject*)frame->f_code;
    if (f_code != module_call_code_) {
        return;
    }
    PyFrame_FastToLocals(frame);
    auto mod_class = PyDict_GetItemString(frame->f_locals, "self");
    PyFrame_LocalsToFast(frame, 0);
    auto module_info = ModuleInfo(mod_class);
    auto hash_id = module_info.get_hash_id();
    if (module_info_cache_.find(hash_id) == module_info_cache_.end()) {
        module_info_cache_.insert({hash_id, module_info});
    }
    module_call_idx_map_.insert({idx, hash_id});
};

int PythonTracer::pyProfileFn(
    PyObject* obj,
    PyFrameObject* frame,
    int what,
    PyObject* arg)
{
    auto ctx = reinterpret_cast<TraceContext*>(obj);
    switch (what) {
        case PyTrace_CALL:
            PythonTracer::singleton().recordPyCall(ctx, frame);
            break;

        case PyTrace_C_CALL:
            PythonTracer::singleton().recordCCall(ctx, frame, arg);
            break;

        case PyTrace_EXCEPTION:
        case PyTrace_RETURN:
            PythonTracer::singleton().recordReturn(ctx, frame, TraceTag::kPy_Return);
            break;

        case PyTrace_C_EXCEPTION:
        case PyTrace_C_RETURN:
            PythonTracer::singleton().recordReturn(ctx, frame, TraceTag::kC_Return);
            break;

        default:
            break;
    }
    return 0;
}

void PythonTracer::call(Command c)
{
    switch (c) {
        case Command::kStartOne:
            PythonTracer::singleton().start(1);
            break;

        case Command::kStartAll:
            PythonTracer::singleton().start();
            break;

        case Command::kStop:
            PythonTracer::singleton().stop();
            break;

        case Command::kClear:
            PythonTracer::singleton().clear();
            break;

        default:
            break;
    }
};

void init()
{
    pybind11::gil_scoped_acquire gil;
    TORCH_CHECK(PyType_Ready(&TraceContextType) == 0, PROF_ERROR(ErrCode::INTERNAL));
    registerFunctions(
        &PythonTracer::call
    );
}
} // python_tracer
} // profiler
} // torch_npu
