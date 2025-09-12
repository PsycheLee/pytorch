#pragma once

#include <Python.h>

#include <array>
#include <filesystem>
#include <optional>
#define PYBIND11_SIMPLE_GIL_MANAGEMENT
#include <c10/util/generic_math.h>
#include <pybind11/gil.h>
#include <torch/csrc/inductor/aoti_runtime/device_utils.h>
#include <torch/csrc/inductor/aoti_runtime/scalar_to_tensor.h>
#include <torch/csrc/inductor/aoti_runtime/utils.h>

using namespace torch::aot_inductor;
namespace py = pybind11;

class RAIIPyObject {
 public:
  RAIIPyObject() : obj_(nullptr) {}
  RAIIPyObject(PyObject *obj) : obj_(obj) {}
  ~RAIIPyObject() { Py_XDECREF(obj_); }
  RAIIPyObject &operator=(const RAIIPyObject &other) {
    if (this != &other) {
      Py_XDECREF(obj_);
      obj_ = other.obj_;
      Py_XINCREF(obj_);
    }
    return *this;
  }
  operator PyObject *() { return obj_; }
  PyObject *get() { return obj_; }

 private:
  PyObject *obj_;
};

using half = at::Half;
using bfloat16 = at::BFloat16;

// Round up to the nearest multiple of 64
[[maybe_unused]] inline int64_t align(int64_t nbytes) {
  const int64_t AOTI_CONST_ALIGNMENT = 64;
  return (nbytes + AOTI_CONST_ALIGNMENT - 1) & -AOTI_CONST_ALIGNMENT;
}
