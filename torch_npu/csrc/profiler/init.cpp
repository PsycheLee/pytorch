#include <torch/csrc/python_headers.h>

#include <c10/core/DeviceType.h>
#include <torch/csrc/Exceptions.h>
#include <torch/csrc/utils/pybind.h>
#include <torch/csrc/autograd/autograd.h>
#include <torch/csrc/autograd/grad_mode.h>
#include <ATen/autocast_mode.h>
#include <torch/csrc/autograd/python_function.h>
#include <torch/csrc/autograd/function.h>
#include <torch/csrc/autograd/utils/wrap_outputs.h>
#include <torch/csrc/autograd/utils/python_arg_parsing.h>
#include <torch/csrc/utils/pycfunction_helpers.h>

#include "torch_npu/csrc/profiler/init.h"
#include "torch_npu/csrc/profiler/profiler_python.h"
#include "torch_npu/csrc/profiler/npu_profiler.h"
#include "torch_npu/csrc/toolkit/profiler/common/utils.h"
#include "torch_npu/csrc/framework/interface/LibAscendHal.h"
#include "torch_npu/csrc/core/npu/NPUException.h"
#include "torch_npu/csrc/npu/Stream.h"

namespace torch_npu {
namespace profiler {

PyObject* profiler_initExtension(PyObject* _unused, PyObject *unused) {
    auto torch_npu_C_module = THPObjectPtr(PyImport_ImportModule("torch_npu._C"));
    if (!torch_npu_C_module) {
        return nullptr;
    }
    auto torch_npu_C_m = py::handle(torch_npu_C_module).cast<py::module>();
    auto m = torch_npu_C_m.def_submodule("_profiler", "_profiler bindings");

    py::enum_<NpuActivityType>(m, "ProfilerActivity")
        .value("CPU", NpuActivityType::CPU)
        .value("NPU", NpuActivityType::NPU);

    py::class_<ExperimentalConfig>(m, "_ExperimentalConfig")
        .def(py::init<std::string, std::string, bool, bool, bool, bool>(),
             py::arg("trace_level") = "Level0",
             py::arg("metrics") = "ACL_AICORE_NONE",
             py::arg("l2_cache") = false,
             py::arg("record_op_args") = false,
             py::arg("msprof_tx") = false,
             py::arg("op_attr") = false
        )
        .def(py::pickle(
            [](const ExperimentalConfig& p) {
                return py::make_tuple(p.trace_level, p.metrics, p.l2_cache, p.record_op_args, p.msprof_tx, p.op_attr);
            },
            [](py::tuple t) {
                if (t.size() < 6) {  // 6表示ExperimentalConfig的配置有六项
                    throw std::runtime_error("Expected atleast 5 values in state" + PROF_ERROR(ErrCode::PARAM));
                }
                return ExperimentalConfig(
                    t[0].cast<std::string>(),
                    t[1].cast<std::string>(),
                    t[2].cast<bool>(),
                    t[3].cast<bool>(),
                    t[4].cast<bool>(),
                    t[5].cast<bool>()
                );
            }
        ));

    py::class_<NpuProfilerConfig>(m, "NpuProfilerConfig")
        .def(py::init<std::string, bool, bool, bool, bool, bool, ExperimentalConfig>());

    m.def("_supported_npu_activities", []() {
        std::set<NpuActivityType> activities {
            NpuActivityType::CPU,
            NpuActivityType::NPU
        };
        return activities;
    });
    m.def("_init_profiler", initNpuProfiler);
    m.def("_start_profiler",
        &startNpuProfiler,
        py::arg("config"),
        py::arg("activities"),
        py::arg("scopes") = std::unordered_set<at::RecordScope>());
    m.def("_stop_profiler", stopNpuProfiler);
    m.def("_finalize_profiler", finalizeNpuProfiler);
    m.def("_get_freq", at_npu::native::getFreq);
    m.def("_get_syscnt_enable", at_npu::native::isSyscntEnable);
    m.def("_get_syscnt", torch_npu::toolkit::profiler::Utils::getClockSyscnt);
    m.def("_get_monotonic", torch_npu::toolkit::profiler::Utils::GetClockMonotonicRawNs);
    m.def("_get_host_uid", torch_npu::toolkit::profiler::Utils::GetHostUid);

    torch_npu::profiler::python_tracer::init();
    Py_RETURN_TRUE;
}

// autograd methods on torch._C
static PyMethodDef TorchProfilerMethods[] = { // NOLINT
    {"_profiler_init", profiler_initExtension, METH_NOARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};


PyMethodDef* profiler_functions() {
    return TorchProfilerMethods;
}

PyObject* mstx_initExtension(PyObject* _unused, PyObject *unused)
{
    auto torch_npu_C_module = THPObjectPtr(PyImport_ImportModule("torch_npu._C"));
    if (!torch_npu_C_module) {
        return nullptr;
    }
    auto torch_npu_C_m = py::handle(torch_npu_C_module).cast<py::module>();
    auto m = torch_npu_C_m.def_submodule("_mstx", "_mstx bindings");
    m.def("_range_start",
        &mstxRangeStart,
        py::arg("message"),
        py::arg("stream") = nullptr);
    m.def("_range_end",
        &mstxRangeEnd,
        py::arg("id"));
    m.def("_mark",
        &mstxMark,
        py::arg("message"),
        py::arg("stream") = nullptr);

    Py_RETURN_TRUE;
}


static PyMethodDef TorchMstxMethods[] = {
    {"_mstx_init", mstx_initExtension, METH_NOARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}
};

PyMethodDef* mstx_functions()
{
    return TorchMstxMethods;
}

Pyobject* MSTXMudule_rangeStart(PyObject* self, PyObject* args)
{
    HANDLE_TH_ERRORS
    PyObject* message_o = nullptr;
    PyObject* stream_o = nullptr;
    if (!PyArg_ParseTuple(args, "oo", &message_o, &stream_o)) {
        return nullptr;
    }
    char * message = static_cast<char *>(PyLong_AsVoidPtr(message_o));
    aclrtStream stream = static_cast<aclrtStream>(PyLong_AsVoidPtr(stream_o));
    mstxRangeStart(std::string(message), stream);
    Py_RETURN_NONE;
    END_HANDLE_TH_ERRORS
}

PyObject* MSTXMudule_rangeEnd(PyObject* self, PyObject* args)
{
    HANDLE_TH_ERRORS
    PyObject* rangeId_o = nullptr;
    if (!PyArg_ParseTuple(args, "o", &rangeId_o)) {
        return nullptr;
    }
    mstxRangeId id = PyLong_AsUnsignedLong(rangeId_o);
    mstxRangeEnd(id);
    Py_RETURN_NONE;
    END_HANDLE_TH_ERRORS
}

Pyobject* MSTXMudule_mark(PyObject* self, PyObject* args)
{
    HANDLE_TH_ERRORS
    PyObject* message_o = nullptr;
    PyObject* stream_o = nullptr;
    if (!PyArg_ParseTuple(args, "oo", &message_o, &stream_o)) {
        return nullptr;
    }
    char * message = static_cast<char *>(PyLong_AsVoidPtr(message_o));
    aclrtStream stream = static_cast<aclrtStream>(PyLong_AsVoidPtr(stream_o));
    mstxRangeId id = (std::string(message), stream);
    return PyLong_FromUnsignedLong(id);
    END_HANDLE_TH_ERRORS
}

static std::vector<PyMethodDef> mstxMethods = {
    {"_range_start", (PyCFunction)MSTXMudule_rangeStart, METH_ARGS, nullptr},
    {"_range_end", (PyCFunction)MSTXMudule_rangeEnd, METH_ARGS, nullptr},
    {"_mark", (PyCFunction)MSTXMudule_mark, METH_ARGS, nullptr},
    {nullptr, nullptr, 0, nullptr}
}

void RegisterMstxModule(PyObject *module)
{
    mstxMethods
    static struct PyModuleDef mstx_module = {
        PyModuleDef_HEAD_INIT,
        "_mstx",
        nullptr,
        -1,
        mstxMethods.data()
    };
    PyObject* mstxModule = PyModule_Create(&mstx_module);
    if (mstxModule == nullptr) {
        return;
    }
    PyModule_AddObject(module, "_mstx", mstxModule);
}
}
}
