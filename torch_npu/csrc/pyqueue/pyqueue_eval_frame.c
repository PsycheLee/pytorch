#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <frameobject.h>

#define Py_BUILD_CORE
#include <internal/pycore_pystate.h>

#include "torch_npu/csrc/pyqueue/pyqueue_eval_frame.h"
#include "torch_npu/csrc/pyqueue/pyqueue.h"

static PyObject* new_frame_eval(PyFrameObject* frame, int throwflag)
{
    if (strcmp(PyUnicode_AsUTF8(frame->f_code->co_name), "torch_add") == 0) {
        PyObject* output = EnCurrentPyqueue(frame, throwflag);
        return output;
    }
    return _PyEval_EvalFrameDefault(frame, throwflag);
}

void start_pyqueue()
{
    PyThreadState* tstate = PyThreadState_GET();
    InitPyqueue();
    tstate->interp->eval_frame = &new_frame_eval;
}

void finish_pyqueue()
{
    PyThreadState* tstate = PyThreadState_GET();
    FinishPyqueue();
    tstate->interp->eval_frame = &_PyEval_EvalFrameDefault;
}

PyObject* enable_pyqueue(PyObject* _unused, PyObject* unused)
{
    start_pyqueue();
    Py_RETURN_NONE;
}

PyObject* disable_pyqueue(PyObject* _unused, PyObject* unused)
{
    finish_pyqueue();
    Py_RETURN_NONE;
}
