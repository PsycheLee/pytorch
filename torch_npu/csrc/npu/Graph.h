#ifndef THNP_GRAPH_INC
#define THNP_GRAPH_INC

#include <torch/csrc/python_headers.h>

struct PyFuncStruct { 
    PyFuncStruct(PyObject *pyFunc, PyObject *pyFuncArgs)
        : pyFunc(pyFunc), pyFuncArgs(pyFuncArgs)
        {
            Py_XINCREF(pyFunc);
            Py_XINCREF(pyFuncArgs);
        }

    PyObject* pyFunc = nullptr;
    PyObject* pyFuncArgs = nullptr;
};

#endif // THNP_GRAPH_INC