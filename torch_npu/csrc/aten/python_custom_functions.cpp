// @generated from /home/TestUser69/pytorch/scripts/../scripts/codegen/templates/python_custom_functions.cpp

// Python bindings for torch.* functions implemented through ATen.
//
// The functions are bound as static methods on a class
// torch._C._VariableFunctions which is also aliased as Variable._torch
// and also copied into 'torch' module.

#include <Python.h>

// Undefine the copysign macro so that at::copysign works as intended with MSVC
// https://github.com/python/cpython/blob/c60394c7fc9cc09b16e9675a3eeb5844b6d8523f/PC/pyconfig.h#L196
#ifdef _MSC_VER
#undef copysign
#endif // _MSC_VER

#include <torch/csrc/autograd/python_variable.h>
#include <torch/csrc/autograd/utils/wrap_outputs.h>
#include <torch/csrc/Dtype.h>
#include <torch/csrc/DynamicTypes.h>
#include <torch/csrc/Exceptions.h>
#include <torch/csrc/utils/out_types.h>
#include <torch/csrc/utils/pybind.h>
#include <torch/csrc/utils/pycfunction_helpers.h>
#include <torch/csrc/utils/python_arg_parser.h>
#include <torch/csrc/utils/tensor_layouts.h>
#include <torch/csrc/utils/tensor_new.h>
#include <torch/csrc/utils/tensor_numpy.h>
#include <torch/csrc/jit/frontend/tracer.h>
#include <torch/csrc/autograd/generated/variable_factories.h>
#include <torch/csrc/utils/structseq.h>
#include <torch/csrc/utils/cuda_lazy_init.h>
#include <ATen/ATen.h>

#include <functional>
#include <initializer_list>
#include <stdexcept>
#include <utility>

#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/utils/LazyInit.h"

using at::Tensor;
using at::Device;
using at::Layout;
using at::Scalar;
using at::ScalarType;
using at::Backend;
using at::OptionalDeviceGuard;
using at::DeviceGuard;
using at::TensorOptions;
using at::IntArrayRef;
using at::Generator;
using at::TensorList;
using at::Dimname;
using at::DimnameList;
using at::ArrayRef;

using torch::utils::check_out_type_matches;
using namespace torch::autograd::utils;

namespace torch_npu { namespace autograd {

static PyObject* THPVariableFunctionsModule = NULL;

// generated forward declarations start here

static PyObject * THPVariable__amp_foreach_non_finite_check_(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable__dropout_with_byte_mask(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable__npu_dropout(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_batch_norm_gather_stats_update(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_batch_norm_reduce(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_copy_memory_(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_crop_and_resize(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_decode_jpeg(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_dropout_with_byte_mask(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_empty_with_format(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_fast_gelu(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_get_npu_format(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_get_storage_size(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_image_normalize(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_image_normalize_(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_img_to_tensor(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_alloc_float_status(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_anchor_response_flags(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_apply_adam(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_batch_nms(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_bert_apply_adam(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_bmmV2(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_bounding_box_decode(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_bounding_box_encode(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_broadcast(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_ciou(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_clear_float_status(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_confusion_transpose(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_conv2d(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_conv3d(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_conv_transpose2d(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_convolution(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_convolution_transpose(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_deformable_conv2d(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_deformable_conv2dbk(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_diou(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_dropout_do_mask(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_dropout_gen_mask(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_dropout_with_add_softmax(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_dtype_cast(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_enque_tensor(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_format_cast(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_format_cast_(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_fused_attention_layernorm_qkv_fwd(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_fused_attention_qkv_grad(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_fused_attention_score(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_fused_attention_score_fwd(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_fused_attention_score_grad(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_get_float_status(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_giou(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_grid_assign_positive(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_gru(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_hcom_allreduce(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_ifmr(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_indexing(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_iou(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_layer_norm_eval(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_layernorm_grad(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_linear(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_lstm(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_lstm_cell(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_masked_fill_range(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_max(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_min(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_mish(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_multi_head_attention(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_nms_rotated(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_nms_v4(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_nms_with_mask(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_normalize_batch(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_one_hot(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_pad(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_ps_roi_pooling(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_ptiou(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_random_choice_with_mask(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_reshape(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_roi_align(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_roi_alignbk(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_rotated_box_decode(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_rotated_box_encode(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_rotated_iou(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_rotated_overlaps(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_scaled_masked_softmax(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_scatter(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_sign_bits_pack(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_sign_bits_unpack(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_silu(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_silu_(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_slice(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_softmax_cross_entropy_with_logits(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_sort_v2(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_stride_add(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_stride_copy(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_sub_sample(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_transpose(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_yolo_boxes_encode(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_one_(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_reverse(PyObject* self_, PyObject* args, PyObject* kwargs);

static PyObject * THPVariable_bartlett_window(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_blackman_window(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_empty(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_empty_like(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_empty_meta(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_empty_strided(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_eye(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_from_file(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_full_like(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_hamming_window(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_hann_window(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_kaiser_window(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_linspace(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_logspace(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_normal(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_ones(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_ones_like(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_rand(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_rand_like(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_randint_like(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_randn(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_randn_like(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_randperm(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_scalar_tensor(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_tril_indices(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_triu_indices(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_zeros(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_zeros_like(PyObject* self_, PyObject* args, PyObject* kwargs);

// Wrapper converts a raised TypeError into returning NotImplemented
// Used to implement binary arithmetic operators
template <PyObject* (*Func)(PyObject*, PyObject*, PyObject*)>
static PyObject * TypeError_to_NotImplemented_(PyObject* self, PyObject* args, PyObject* kwargs) {
  PyObject* ret = Func(self, args, kwargs);
  if (!ret && PyErr_ExceptionMatches(PyExc_TypeError)) {
    PyErr_Clear();
    Py_INCREF(Py_NotImplemented);
    ret = Py_NotImplemented;
  }
  return ret;
}


inline Tensor dispatch_arange(Scalar end, Tensor result) {
  pybind11::gil_scoped_release no_gil;
  return at::arange_out(result, end);
}

inline Tensor dispatch_arange(Scalar end, const TensorOptions& options) {
  torch_npu::utils::maybe_initialize_npu(options);
  pybind11::gil_scoped_release no_gil;
  return torch::arange(end, options);
}

inline Tensor dispatch_arange(Scalar start, Scalar end, Scalar step, Tensor result) {
  pybind11::gil_scoped_release no_gil;
  return at::arange_out(result, start, end, step);
}

inline Tensor dispatch_arange(Scalar start, Scalar end, Scalar step, const TensorOptions& options) {
  torch_npu::utils::maybe_initialize_npu(options);
  pybind11::gil_scoped_release no_gil;
  return torch::arange(start, end, step, options);
}


static PyObject * THPVariable_arange(PyObject* self, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "arange(Scalar end, *, Tensor out=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
    "arange(Scalar start, Scalar end, Scalar step=1, *, Tensor out=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
      }, true);

  torch::ParsedArgs<9> parsed_args;
  auto r = parser.parse(args, kwargs, parsed_args);

  if(r.has_torch_function()) {
    return torch::handle_torch_function(r, args, kwargs, THPVariableFunctionsModule, "torch");
  }

  if (r.idx == 0) {
    auto device  = at_npu::key::parse_npu_device(r.args[4]);
    if (r.isNone(1)) {
      auto end = r.scalar(0);
      // NOTE: r.scalartype(X) gives the default dtype if r.isNone(X)
      c10::optional<ScalarType> scalarType = r.scalartypeOptional(2);
      const auto options = TensorOptions()
          .dtype(scalarType)
          .device(device)
          .layout(r.layout(3))
          .requires_grad(r.toBool(6))
          .pinned_memory(r.toBool(5));
      return torch::autograd::utils::wrap(dispatch_arange(end, options));
    } else {
      TORCH_CHECK(!r.toBool(5), " `pin_memory` and `out` parameters are incompatible");
      check_out_type_matches(r.tensor(1), r.scalartype(2), r.isNone(2), r.layout(3),
                             device, r.isNone(4));
      return torch::autograd::utils::wrap(dispatch_arange(r.scalar(0), r.tensor(1)).set_requires_grad(r.toBool(6)));
    }
  } else if (r.idx == 1) {
    auto device = at_npu::key::parse_npu_device(r.args[6]);
    if (r.isNone(3)) {
      auto start = r.scalar(0);
      auto end = r.scalar(1);
      auto step = r.scalar(2);
      // NOTE: r.scalartype(X) gives the default dtype if r.isNone(X)
      c10::optional<ScalarType> scalarType = r.scalartypeOptional(4);
      const auto options = TensorOptions()
          .dtype(scalarType)
          .device(device)
          .layout(r.layout(5))
          .requires_grad(r.toBool(8))
          .pinned_memory(r.toBool(7));
      return torch::autograd::utils::wrap(dispatch_arange(start, end, step, options));
    } else {
      TORCH_CHECK(!r.toBool(7), " `pin_memory` and `out` parameters are incompatible");
      check_out_type_matches(r.tensor(3), r.scalartype(4), r.isNone(4), r.layout(5), device, r.isNone(6));
      return torch::autograd::utils::wrap(dispatch_arange(r.scalar(0), r.scalar(1), r.scalar(2), r.tensor(3)).set_requires_grad(r.toBool(8)));
    }
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

inline Tensor dispatch_range(Scalar start, Scalar end, Scalar step, Tensor result) {
  pybind11::gil_scoped_release no_gil;
  OptionalDeviceGuard device_guard(at::device_of(result));
  return at::range_out(result, start, end, step);
}

inline Tensor dispatch_range(Scalar start, Scalar end, Scalar step, const TensorOptions& options) {
  torch_npu::utils::maybe_initialize_npu(options);
  pybind11::gil_scoped_release no_gil;
  DeviceGuard device_guard(options.device());
  return torch::range(start, end, step, options);
}

static PyObject * THPVariable_range(PyObject* self, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "range(Scalar start, Scalar end, Scalar step=1, *, Tensor out=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool requires_grad=False)",
  });

  torch::ParsedArgs<8> parsed_args;
  auto r = parser.parse(args, kwargs, parsed_args);
  auto device = at_npu::key::parse_npu_device(r.args[6]);
  if (r.idx == 0) {
    auto ret = PyErr_WarnEx(
        PyExc_UserWarning,
        "torch.range is deprecated and will be removed in a future release "
        "because its behavior is inconsistent with Python's range builtin. "
        "Instead, use torch.arange, which produces values in [start, end).",
        1);
    if (ret != 0) throw python_error();
    if (r.isNone(3)) {
      const auto options = TensorOptions()
          .dtype(r.scalartype(4))
          .device(device)
          .layout(r.layout(5))
          .requires_grad(r.toBool(7));
      return torch::autograd::utils::wrap(dispatch_range(r.scalar(0), r.scalar(1), r.scalar(2), options));
    } else {
      check_out_type_matches(r.tensor(3), r.scalartype(4), r.isNone(4),
                             r.layout(5), device, r.isNone(6));
      return torch::autograd::utils::wrap(dispatch_range(r.scalar(0), r.scalar(1), r.scalar(2), r.tensor(3)).set_requires_grad(r.toBool(7)));
    }
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

inline Tensor dispatch_full(
    IntArrayRef size,
    Scalar fill_val,
    const TensorOptions& options) {
  torch_npu::utils::maybe_initialize_npu(options);
  pybind11::gil_scoped_release no_gil;
  return at::full(size, fill_val, options);
}

inline Tensor dispatch_full(
    IntArrayRef size,
    Scalar fill_val,
    c10::optional<DimnameList> names,
    const TensorOptions& options) {
  torch_npu::utils::maybe_initialize_npu(options);
  pybind11::gil_scoped_release no_gil;
  return at::full(size, fill_val, names, options);
}

inline Tensor dispatch_full(
    IntArrayRef size,
    Scalar fill_val,
    Tensor result) {
  pybind11::gil_scoped_release no_gil;
  return at::full_out(result, size, fill_val);
}

static PyObject * THPVariable_full(PyObject* self, PyObject* args, PyObject* kwargs) {
  HANDLE_TH_ERRORS

  static torch::PythonArgParser parser({
    "full(IntArrayRef size, Scalar fill_value, *, Tensor out=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
    "full(IntArrayRef size, Scalar fill_value, *, DimnameList names=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
      }, true);

  // Acquires (common) arguments
  torch::ParsedArgs<8> parsed_args;
  auto r = parser.parse(args, kwargs, parsed_args);

  if(r.has_torch_function()) {
    return torch::handle_torch_function(r, args, kwargs, THPVariableFunctionsModule, "torch");
  }

  auto size = r.intlist(0);
  auto fill_val = r.scalar(1);
  auto device = at_npu::key::parse_npu_device(r.args[5]);
  const auto options = TensorOptions{}
      .dtype(r.scalartypeOptional(3))
      .layout(r.layout(4))
      .device(device)
      .pinned_memory(r.toBool(6));

  if (r.idx == 0) {
    // full
    if (r.isNone(2)) {
      return torch::autograd::utils::wrap(dispatch_full(size, fill_val, options).set_requires_grad(r.toBool(7)));
    }

    // full.out
    // Validates out tensor and other kwargs
    auto result = r.tensor(2);
    TORCH_CHECK(!r.toBool(6), " `pin_memory` and `out` parameters are incompatible");
    check_out_type_matches(result, r.scalartype(3), r.isNone(3), r.layout(4), device, r.isNone(5));

    return torch::autograd::utils::wrap(dispatch_full(size, fill_val, result).set_requires_grad(r.toBool(7)));
  } else if (r.idx == 1) {
    // full.names
    if (r.isNone(2)) {
      return torch::autograd::utils::wrap(dispatch_full(size, fill_val, c10::nullopt, options).set_requires_grad(r.toBool(7)));
    }

    // Converts from c10::optional<std:vector...> to c10::optional<ArrayRef...>
    auto raw_names = r.toDimnameListOptional(2);
    c10::optional<DimnameList> names(*raw_names);
    return torch::autograd::utils::wrap(dispatch_full(size, fill_val, names, options).set_requires_grad(r.toBool(7)));
  }

  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

inline Tensor dispatch_randint(int64_t high, IntArrayRef size, c10::optional<Generator> generator, Tensor result) {
  pybind11::gil_scoped_release no_gil;
  return at::randint_out(result, high, size, generator);
}
inline Tensor dispatch_randint(int64_t high, IntArrayRef size, c10::optional<Generator> generator, const TensorOptions & options) {
  torch_npu::utils::maybe_initialize_npu(options);
  pybind11::gil_scoped_release no_gil;
  return torch::randint(high, size, generator, options);
}
inline Tensor dispatch_randint(int64_t high, IntArrayRef size, Tensor result) {
  pybind11::gil_scoped_release no_gil;
  return at::randint_out(result, high, size);
}
inline Tensor dispatch_randint(int64_t high, IntArrayRef size, const TensorOptions & options) {
  torch_npu::utils::maybe_initialize_npu(options);
  pybind11::gil_scoped_release no_gil;
  return torch::randint(high, size, options);
}
inline Tensor dispatch_randint(int64_t low, int64_t high, IntArrayRef size, c10::optional<Generator> generator, Tensor result) {
  pybind11::gil_scoped_release no_gil;
  return at::randint_out(result, low, high, size, generator);
}
inline Tensor dispatch_randint(int64_t low, int64_t high, IntArrayRef size, c10::optional<Generator> generator, const TensorOptions & options) {
  torch_npu::utils::maybe_initialize_npu(options);
  pybind11::gil_scoped_release no_gil;
  return torch::randint(low, high, size, generator, options);
}
inline Tensor dispatch_randint(int64_t low, int64_t high, IntArrayRef size, Tensor result) {
  pybind11::gil_scoped_release no_gil;
  return at::randint_out(result, low, high, size);
}
inline Tensor dispatch_randint(int64_t low, int64_t high, IntArrayRef size, const TensorOptions & options) {
  torch_npu::utils::maybe_initialize_npu(options);
  pybind11::gil_scoped_release no_gil;
  return torch::randint(low, high, size, options);
}

static PyObject * THPVariable_randint(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "randint(int64_t high, IntArrayRef size, *, Generator generator=None, Tensor out=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool requires_grad=False)",
    "randint(int64_t low, int64_t high, IntArrayRef size, *, Generator generator=None, Tensor out=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool requires_grad=False)",
      }, false);

  torch::ParsedArgs<9> parsed_args;
  auto r = parser.parse(args, kwargs, parsed_args);

  if(r.has_torch_function()) {
    return torch::handle_torch_function(r, args, kwargs, THPVariableFunctionsModule, "torch");
  }

  if (r.idx == 0) {
    auto device = at_npu::key::parse_npu_device(r.args[6]);
    if (r.isNone(3)) {
      auto high = r.toInt64(0);
      auto size = r.intlist(1);
      auto generator = r.generator(2);
      // NOTE: r.scalartype(X) gives the default dtype if r.isNone(X)
      auto dtype = r.scalartypeWithDefault(4, at::ScalarType::Long);
      const auto options = TensorOptions()
          .dtype(dtype)
          .device(device)
          .layout(r.layout(5))
          .requires_grad(r.toBool(7));
      return torch::autograd::utils::wrap(dispatch_randint(high, size, generator, options));
    } else {
      check_out_type_matches(r.tensor(3), r.scalartype(4), r.isNone(4),
                             r.layout(5), device, r.isNone(6));
      return torch::autograd::utils::wrap(dispatch_randint(r.toInt64(0), r.intlist(1), r.generator(2), r.tensor(3)).set_requires_grad(r.toBool(7)));
    }
  } else if (r.idx == 1) {
    auto device = at_npu::key::parse_npu_device(r.args[7]);
    if (r.isNone(4)) {
      auto low = r.toInt64(0);
      auto high = r.toInt64(1);
      auto size = r.intlist(2);
      auto generator = r.generator(3);
      // NOTE: r.scalartype(X) gives the default dtype if r.isNone(X)
      auto dtype = r.scalartypeWithDefault(5, at::ScalarType::Long);

      const auto options = TensorOptions()
          .dtype(dtype)
          .device(device)
          .layout(r.layout(6))
          .requires_grad(r.toBool(8));
      return torch::autograd::utils::wrap(dispatch_randint(low, high, size, generator, options));
    } else {
      check_out_type_matches(r.tensor(4), r.scalartype(5), r.isNone(5), r.layout(6), device, r.isNone(7));
      return torch::autograd::utils::wrap(dispatch_randint(r.toInt64(0), r.toInt64(1), r.intlist(2), r.generator(3), r.tensor(4)).set_requires_grad(r.toBool(8)));
    }
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

static PyObject * THPVariable_tensor(PyObject* self, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  if (kwargs && PyDict_Check(kwargs) && PyDict_Contains(kwargs, THPUtils_internString("device"))) {
    PyObject* obj = PyDict_GetItem(kwargs, THPUtils_internString("device"));
    auto device = at_npu::key::parse_npu_device(obj);
    torch_npu::utils::maybe_initialize_npu(device);
    PyDict_SetItem(kwargs, THPUtils_internString("device"), THPDevice_New(device));
  }
  return THPVariable_Wrap(torch::utils::tensor_ctor(torch::tensors::get_default_dispatch_key(), torch::tensors::get_default_scalar_type(), args, kwargs));
  END_HANDLE_TH_ERRORS
}

static PyObject *THPVariable_new_device(PyObject* self, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "Device(std::string type, int64_t? index=-1)",
    "Device(Device device)"
  });
  torch::ParsedArgs<2> parsed_args;
  auto r = parser.parse(args, kwargs, parsed_args);
  if (r.idx == 1) {
    auto device = at_npu::key::parse_npu_device(r.args[0]);
    return THPDevice_New(device);
  } else if (r.idx == 0) {
    auto as_device = at_npu::key::parse_npu_device(r.args[0]);  // this works, because device can take strings
    auto device_type = r.string(0);
    int32_t device_index = -1;
    if (!r.isNone(1)) {
      device_index = r.toInt64(1);
      // -1 is allowed in ATen/C++, to mean the default device, but not in
      // Python.
      TORCH_CHECK(device_index >= 0, "Device index must not be negative");
    }
    if (as_device.has_index()) {
      if (device_index != -1) {
        throw std::runtime_error("type (string) including an index but not equal to index: " 
                                  + device_type + ", argument index = " + std::to_string(device_index));
      } else {
        device_index = as_device.index();
      }

    }
    at::Device device(as_device.type(), device_index);
    return THPDevice_New(device);
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

// XXX: ops that are bound here are not exposed to the C++ api nor the JIT.
// Any new ops added here should be accompanied with a comment why they are not
// being registered through native_functions.yaml, and be tagged cpp / JIT
static PyMethodDef torch_functions[] = {
  {"tensor", castPyCFunctionWithKeywords(THPVariable_tensor), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"new_device", castPyCFunctionWithKeywords(THPVariable_new_device), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"arange", castPyCFunctionWithKeywords(THPVariable_arange), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"full", castPyCFunctionWithKeywords(THPVariable_full), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"randint", castPyCFunctionWithKeywords(THPVariable_randint), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"range", castPyCFunctionWithKeywords(THPVariable_range), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"_amp_foreach_non_finite_check_", castPyCFunctionWithKeywords(THPVariable__amp_foreach_non_finite_check_), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"_dropout_with_byte_mask", castPyCFunctionWithKeywords(THPVariable__dropout_with_byte_mask), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"_npu_dropout", castPyCFunctionWithKeywords(THPVariable__npu_dropout), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"batch_norm_gather_stats_update", castPyCFunctionWithKeywords(THPVariable_batch_norm_gather_stats_update), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"batch_norm_reduce", castPyCFunctionWithKeywords(THPVariable_batch_norm_reduce), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"copy_memory_", castPyCFunctionWithKeywords(THPVariable_copy_memory_), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"crop_and_resize", castPyCFunctionWithKeywords(THPVariable_crop_and_resize), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"decode_jpeg", castPyCFunctionWithKeywords(THPVariable_decode_jpeg), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"dropout_with_byte_mask", castPyCFunctionWithKeywords(THPVariable_dropout_with_byte_mask), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"empty_with_format", castPyCFunctionWithKeywords(THPVariable_empty_with_format), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"fast_gelu", castPyCFunctionWithKeywords(THPVariable_fast_gelu), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"get_npu_format", castPyCFunctionWithKeywords(THPVariable_get_npu_format), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"get_storage_size", castPyCFunctionWithKeywords(THPVariable_get_storage_size), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"image_normalize", castPyCFunctionWithKeywords(THPVariable_image_normalize), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"image_normalize_", castPyCFunctionWithKeywords(THPVariable_image_normalize_), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"img_to_tensor", castPyCFunctionWithKeywords(THPVariable_img_to_tensor), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_alloc_float_status", castPyCFunctionWithKeywords(THPVariable_npu_alloc_float_status), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_anchor_response_flags", castPyCFunctionWithKeywords(THPVariable_npu_anchor_response_flags), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_apply_adam", castPyCFunctionWithKeywords(THPVariable_npu_apply_adam), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_batch_nms", castPyCFunctionWithKeywords(THPVariable_npu_batch_nms), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_bert_apply_adam", castPyCFunctionWithKeywords(THPVariable_npu_bert_apply_adam), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_bmmV2", castPyCFunctionWithKeywords(THPVariable_npu_bmmV2), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_bounding_box_decode", castPyCFunctionWithKeywords(THPVariable_npu_bounding_box_decode), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_bounding_box_encode", castPyCFunctionWithKeywords(THPVariable_npu_bounding_box_encode), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_broadcast", castPyCFunctionWithKeywords(THPVariable_npu_broadcast), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_ciou", castPyCFunctionWithKeywords(THPVariable_npu_ciou), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_clear_float_status", castPyCFunctionWithKeywords(THPVariable_npu_clear_float_status), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_confusion_transpose", castPyCFunctionWithKeywords(THPVariable_npu_confusion_transpose), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_conv2d", castPyCFunctionWithKeywords(THPVariable_npu_conv2d), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_conv3d", castPyCFunctionWithKeywords(THPVariable_npu_conv3d), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_conv_transpose2d", castPyCFunctionWithKeywords(THPVariable_npu_conv_transpose2d), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_convolution", castPyCFunctionWithKeywords(THPVariable_npu_convolution), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_convolution_transpose", castPyCFunctionWithKeywords(THPVariable_npu_convolution_transpose), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_deformable_conv2d", castPyCFunctionWithKeywords(THPVariable_npu_deformable_conv2d), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_deformable_conv2dbk", castPyCFunctionWithKeywords(THPVariable_npu_deformable_conv2dbk), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_diou", castPyCFunctionWithKeywords(THPVariable_npu_diou), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_dropout_do_mask", castPyCFunctionWithKeywords(THPVariable_npu_dropout_do_mask), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_dropout_gen_mask", castPyCFunctionWithKeywords(THPVariable_npu_dropout_gen_mask), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_dropout_with_add_softmax", castPyCFunctionWithKeywords(THPVariable_npu_dropout_with_add_softmax), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_dtype_cast", castPyCFunctionWithKeywords(THPVariable_npu_dtype_cast), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_enque_tensor", castPyCFunctionWithKeywords(THPVariable_npu_enque_tensor), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_format_cast", castPyCFunctionWithKeywords(THPVariable_npu_format_cast), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_format_cast_", castPyCFunctionWithKeywords(THPVariable_npu_format_cast_), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_fused_attention_layernorm_qkv_fwd", castPyCFunctionWithKeywords(THPVariable_npu_fused_attention_layernorm_qkv_fwd), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_fused_attention_qkv_grad", castPyCFunctionWithKeywords(THPVariable_npu_fused_attention_qkv_grad), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_fused_attention_score", castPyCFunctionWithKeywords(THPVariable_npu_fused_attention_score), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_fused_attention_score_fwd", castPyCFunctionWithKeywords(THPVariable_npu_fused_attention_score_fwd), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_fused_attention_score_grad", castPyCFunctionWithKeywords(THPVariable_npu_fused_attention_score_grad), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_get_float_status", castPyCFunctionWithKeywords(THPVariable_npu_get_float_status), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_giou", castPyCFunctionWithKeywords(THPVariable_npu_giou), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_grid_assign_positive", castPyCFunctionWithKeywords(THPVariable_npu_grid_assign_positive), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_gru", castPyCFunctionWithKeywords(THPVariable_npu_gru), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_hcom_allreduce", castPyCFunctionWithKeywords(THPVariable_npu_hcom_allreduce), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_ifmr", castPyCFunctionWithKeywords(THPVariable_npu_ifmr), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_indexing", castPyCFunctionWithKeywords(THPVariable_npu_indexing), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_iou", castPyCFunctionWithKeywords(THPVariable_npu_iou), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_layer_norm_eval", castPyCFunctionWithKeywords(THPVariable_npu_layer_norm_eval), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_layernorm_grad", castPyCFunctionWithKeywords(THPVariable_npu_layernorm_grad), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_linear", castPyCFunctionWithKeywords(THPVariable_npu_linear), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_lstm", castPyCFunctionWithKeywords(THPVariable_npu_lstm), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_lstm_cell", castPyCFunctionWithKeywords(THPVariable_npu_lstm_cell), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_masked_fill_range", castPyCFunctionWithKeywords(THPVariable_npu_masked_fill_range), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_max", castPyCFunctionWithKeywords(THPVariable_npu_max), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_min", castPyCFunctionWithKeywords(THPVariable_npu_min), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_mish", castPyCFunctionWithKeywords(THPVariable_npu_mish), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_multi_head_attention", castPyCFunctionWithKeywords(THPVariable_npu_multi_head_attention), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_nms_rotated", castPyCFunctionWithKeywords(THPVariable_npu_nms_rotated), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_nms_v4", castPyCFunctionWithKeywords(THPVariable_npu_nms_v4), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_nms_with_mask", castPyCFunctionWithKeywords(THPVariable_npu_nms_with_mask), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_normalize_batch", castPyCFunctionWithKeywords(THPVariable_npu_normalize_batch), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_one_hot", castPyCFunctionWithKeywords(THPVariable_npu_one_hot), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_pad", castPyCFunctionWithKeywords(THPVariable_npu_pad), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_ps_roi_pooling", castPyCFunctionWithKeywords(THPVariable_npu_ps_roi_pooling), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_ptiou", castPyCFunctionWithKeywords(THPVariable_npu_ptiou), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_random_choice_with_mask", castPyCFunctionWithKeywords(THPVariable_npu_random_choice_with_mask), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_reshape", castPyCFunctionWithKeywords(THPVariable_npu_reshape), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_roi_align", castPyCFunctionWithKeywords(THPVariable_npu_roi_align), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_roi_alignbk", castPyCFunctionWithKeywords(THPVariable_npu_roi_alignbk), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_rotated_box_decode", castPyCFunctionWithKeywords(THPVariable_npu_rotated_box_decode), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_rotated_box_encode", castPyCFunctionWithKeywords(THPVariable_npu_rotated_box_encode), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_rotated_iou", castPyCFunctionWithKeywords(THPVariable_npu_rotated_iou), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_rotated_overlaps", castPyCFunctionWithKeywords(THPVariable_npu_rotated_overlaps), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_scaled_masked_softmax", castPyCFunctionWithKeywords(THPVariable_npu_scaled_masked_softmax), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_scatter", castPyCFunctionWithKeywords(THPVariable_npu_scatter), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_sign_bits_pack", castPyCFunctionWithKeywords(THPVariable_npu_sign_bits_pack), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_sign_bits_unpack", castPyCFunctionWithKeywords(THPVariable_npu_sign_bits_unpack), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_silu", castPyCFunctionWithKeywords(THPVariable_npu_silu), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_silu_", castPyCFunctionWithKeywords(THPVariable_npu_silu_), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_slice", castPyCFunctionWithKeywords(THPVariable_npu_slice), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_softmax_cross_entropy_with_logits", castPyCFunctionWithKeywords(THPVariable_npu_softmax_cross_entropy_with_logits), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_sort_v2", castPyCFunctionWithKeywords(THPVariable_npu_sort_v2), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_stride_add", castPyCFunctionWithKeywords(THPVariable_npu_stride_add), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_stride_copy", castPyCFunctionWithKeywords(THPVariable_npu_stride_copy), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_sub_sample", castPyCFunctionWithKeywords(THPVariable_npu_sub_sample), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_transpose", castPyCFunctionWithKeywords(THPVariable_npu_transpose), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_yolo_boxes_encode", castPyCFunctionWithKeywords(THPVariable_npu_yolo_boxes_encode), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"one_", castPyCFunctionWithKeywords(THPVariable_one_), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"reverse", castPyCFunctionWithKeywords(THPVariable_reverse), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"bartlett_window", castPyCFunctionWithKeywords(THPVariable_bartlett_window), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"blackman_window", castPyCFunctionWithKeywords(THPVariable_blackman_window), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"empty", castPyCFunctionWithKeywords(THPVariable_empty), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"empty_like", castPyCFunctionWithKeywords(THPVariable_empty_like), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"empty_meta", castPyCFunctionWithKeywords(THPVariable_empty_meta), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"empty_strided", castPyCFunctionWithKeywords(THPVariable_empty_strided), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"eye", castPyCFunctionWithKeywords(THPVariable_eye), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"from_file", castPyCFunctionWithKeywords(THPVariable_from_file), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"full_like", castPyCFunctionWithKeywords(THPVariable_full_like), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"hamming_window", castPyCFunctionWithKeywords(THPVariable_hamming_window), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"hann_window", castPyCFunctionWithKeywords(THPVariable_hann_window), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"kaiser_window", castPyCFunctionWithKeywords(THPVariable_kaiser_window), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"linspace", castPyCFunctionWithKeywords(THPVariable_linspace), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"logspace", castPyCFunctionWithKeywords(THPVariable_logspace), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"normal", castPyCFunctionWithKeywords(THPVariable_normal), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"ones", castPyCFunctionWithKeywords(THPVariable_ones), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"ones_like", castPyCFunctionWithKeywords(THPVariable_ones_like), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"rand", castPyCFunctionWithKeywords(THPVariable_rand), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"rand_like", castPyCFunctionWithKeywords(THPVariable_rand_like), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"randint_like", castPyCFunctionWithKeywords(THPVariable_randint_like), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"randn", castPyCFunctionWithKeywords(THPVariable_randn), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"randn_like", castPyCFunctionWithKeywords(THPVariable_randn_like), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"randperm", castPyCFunctionWithKeywords(THPVariable_randperm), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"scalar_tensor", castPyCFunctionWithKeywords(THPVariable_scalar_tensor), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"tril_indices", castPyCFunctionWithKeywords(THPVariable_tril_indices), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"triu_indices", castPyCFunctionWithKeywords(THPVariable_triu_indices), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"zeros", castPyCFunctionWithKeywords(THPVariable_zeros), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"zeros_like", castPyCFunctionWithKeywords(THPVariable_zeros_like), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {NULL}
};

static PyTypeObject THPVariableFunctions = {
  PyVarObject_HEAD_INIT(NULL, 0)
  "torch_npu._C._VariableFunctionsClass",    /* tp_name */
  0,                                     /* tp_basicsize */
  0,                                     /* tp_itemsize */
  0,                                     /* tp_dealloc */
  0,                                     /* tp_vectorcall_offset */
  0,                                     /* tp_getattr */
  0,                                     /* tp_setattr */
  0,                                     /* tp_reserved */
  0,                                     /* tp_repr */
  0,                                     /* tp_as_number */
  0,                                     /* tp_as_sequence */
  0,                                     /* tp_as_mapping */
  0,                                     /* tp_hash  */
  0,                                     /* tp_call */
  0,                                     /* tp_str */
  0,                                     /* tp_getattro */
  0,                                     /* tp_setattro */
  0,                                     /* tp_as_buffer */
  Py_TPFLAGS_DEFAULT,                    /* tp_flags */
  NULL,                                  /* tp_doc */
  0,                                     /* tp_traverse */
  0,                                     /* tp_clear */
  0,                                     /* tp_richcompare */
  0,                                     /* tp_weaklistoffset */
  0,                                     /* tp_iter */
  0,                                     /* tp_iternext */
  torch_functions,                       /* tp_methods */
  0,                                     /* tp_members */
  0,                                     /* tp_getset */
  0,                                     /* tp_base */
  0,                                     /* tp_dict */
  0,                                     /* tp_descr_get */
  0,                                     /* tp_descr_set */
  0,                                     /* tp_dictoffset */
  0,                                     /* tp_init */
  0,                                     /* tp_alloc */
  0                                      /* tp_new */
};

void initTorchFunctions(PyObject* module) {
  if (PyType_Ready(&THPVariableFunctions) < 0) {
    throw python_error();
  }
  Py_INCREF(&THPVariableFunctions);

  // Steals
  Py_INCREF(&THPVariableFunctions);
  if (PyModule_AddObject(module, "_VariableFunctionsClass", reinterpret_cast<PyObject*>(&THPVariableFunctions)) < 0) {
    throw python_error();
  }
  // PyType_GenericNew returns a new reference
  THPVariableFunctionsModule = PyType_GenericNew(&THPVariableFunctions, Py_None, Py_None);
  // PyModule_AddObject steals a reference
  if (PyModule_AddObject(module, "_VariableFunctions", THPVariableFunctionsModule) < 0) {
    throw python_error();
  }
}

// generated methods start here

// _amp_foreach_non_finite_check_
static PyObject * THPVariable__amp_foreach_non_finite_check_(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "_amp_foreach_non_finite_check_(TensorList scaled_grads)",
  }, /*traceable=*/false);
  torch::ParsedArgs<1> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::_amp_foreach_non_finite_check_(Tensor[] scaled_grads) -> bool
  
  auto dispatch__amp_foreach_non_finite_check_ = [](at::TensorList scaled_grads) -> bool {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("_amp_foreach_non_finite_check_", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::_amp_foreach_non_finite_check_(scaled_grads);
  };
  return wrap(dispatch__amp_foreach_non_finite_check_(_r.tensorlist(0)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// _dropout_with_byte_mask
static PyObject * THPVariable__dropout_with_byte_mask(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "_dropout_with_byte_mask(Tensor input, double p)",
  }, /*traceable=*/true);
  torch::ParsedArgs<2> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::_dropout_with_byte_mask(Tensor self, float p) -> (Tensor, Tensor)
  
  auto dispatch__dropout_with_byte_mask = [](const at::Tensor & self, double p) -> ::std::tuple<at::Tensor,at::Tensor> {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("_dropout_with_byte_mask", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::_dropout_with_byte_mask(self, p);
  };
  return wrap(dispatch__dropout_with_byte_mask(_r.tensor(0), _r.toDouble(1)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// _npu_dropout
static PyObject * THPVariable__npu_dropout(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "_npu_dropout(Tensor input, double p)",
  }, /*traceable=*/true);
  torch::ParsedArgs<2> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::_npu_dropout(Tensor self, float p) -> (Tensor, Tensor)
  
  auto dispatch__npu_dropout = [](const at::Tensor & self, double p) -> ::std::tuple<at::Tensor,at::Tensor> {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("_npu_dropout", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::_npu_dropout(self, p);
  };
  return wrap(dispatch__npu_dropout(_r.tensor(0), _r.toDouble(1)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// batch_norm_gather_stats_update
static PyObject * THPVariable_batch_norm_gather_stats_update(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "batch_norm_gather_stats_update(Tensor input, Tensor mean, Tensor invstd, Tensor? running_mean, Tensor? running_var, double momentum, double eps, Tensor counts)",
  }, /*traceable=*/true);
  torch::ParsedArgs<8> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::batch_norm_gather_stats_update(Tensor input, Tensor mean, Tensor invstd, Tensor? running_mean, Tensor? running_var, float momentum, float eps, Tensor counts) -> (Tensor, Tensor)
  
  auto dispatch_batch_norm_gather_stats_update = [](const at::Tensor & input, const at::Tensor & mean, const at::Tensor & invstd, const c10::optional<at::Tensor> & running_mean, const c10::optional<at::Tensor> & running_var, double momentum, double eps, const at::Tensor & counts) -> ::std::tuple<at::Tensor,at::Tensor> {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("batch_norm_gather_stats_update", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::batch_norm_gather_stats_update(input, mean, invstd, running_mean, running_var, momentum, eps, counts);
  };
  return wrap(dispatch_batch_norm_gather_stats_update(_r.tensor(0), _r.tensor(1), _r.tensor(2), _r.optionalTensor(3), _r.optionalTensor(4), _r.toDouble(5), _r.toDouble(6), _r.tensor(7)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// batch_norm_reduce
static PyObject * THPVariable_batch_norm_reduce(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "batch_norm_reduce(Tensor input, double eps)",
  }, /*traceable=*/true);
  torch::ParsedArgs<2> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::batch_norm_reduce(Tensor input, float eps) -> (Tensor, Tensor)
  
  auto dispatch_batch_norm_reduce = [](const at::Tensor & input, double eps) -> ::std::tuple<at::Tensor,at::Tensor> {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("batch_norm_reduce", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::batch_norm_reduce(input, eps);
  };
  return wrap(dispatch_batch_norm_reduce(_r.tensor(0), _r.toDouble(1)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// copy_memory_
static PyObject * THPVariable_copy_memory_(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "copy_memory_(Tensor input, Tensor src, bool non_blocking=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<3> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::copy_memory_(Tensor(a!) self, Tensor src, bool non_blocking=False) -> Tensor(a!)
  
  auto dispatch_copy_memory_ = [](at::Tensor self, const at::Tensor & src, bool non_blocking) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("copy_memory_", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::copy_memory_(self, src, non_blocking);
  };
  return wrap(dispatch_copy_memory_(_r.tensor(0), _r.tensor(1), _r.toBool(2)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// crop_and_resize
static PyObject * THPVariable_crop_and_resize(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "crop_and_resize(Tensor input, ArrayRef<double>? boxes, IntArrayRef box_index, IntArrayRef crop_size, double extrapolation_value=0, std::string method=\"bilinear\")",
  }, /*traceable=*/true);
  torch::ParsedArgs<6> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::crop_and_resize(Tensor self, float[]? boxes, int[] box_index, int[] crop_size, float extrapolation_value=0, str method="bilinear") -> Tensor
  
  auto dispatch_crop_and_resize = [](const at::Tensor & self, c10::optional<at::ArrayRef<double>> boxes, at::IntArrayRef box_index, at::IntArrayRef crop_size, double extrapolation_value, std::string method) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("crop_and_resize", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::crop_and_resize(self, boxes, box_index, crop_size, extrapolation_value, method);
  };
  return wrap(dispatch_crop_and_resize(_r.tensor(0), _r.doublelistOptional(1), _r.intlist(2), _r.intlist(3), _r.toDouble(4), _r.string(5)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// decode_jpeg
static PyObject * THPVariable_decode_jpeg(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "decode_jpeg(Tensor input, IntArrayRef image_shape, int64_t channels=3)",
  }, /*traceable=*/true);
  torch::ParsedArgs<3> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::decode_jpeg(Tensor self, int[] image_shape, int channels=3) -> Tensor
  
  auto dispatch_decode_jpeg = [](const at::Tensor & self, at::IntArrayRef image_shape, int64_t channels) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("decode_jpeg", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::decode_jpeg(self, image_shape, channels);
  };
  return wrap(dispatch_decode_jpeg(_r.tensor(0), _r.intlist(1), _r.toInt64(2)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// dropout_with_byte_mask
static PyObject * THPVariable_dropout_with_byte_mask(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "dropout_with_byte_mask(Tensor input, double p, bool train)",
  }, /*traceable=*/true);
  torch::ParsedArgs<3> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::dropout_with_byte_mask(Tensor self, float p, bool train) -> Tensor
  
  auto dispatch_dropout_with_byte_mask = [](const at::Tensor & self, double p, bool train) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("dropout_with_byte_mask", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::dropout_with_byte_mask(self, p, train);
  };
  return wrap(dispatch_dropout_with_byte_mask(_r.tensor(0), _r.toDouble(1), _r.toBool(2)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
\
// empty_with_format
static PyObject * THPVariable_empty_with_format(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "empty_with_format(IntArrayRef size, *, int64_t acl_format=2, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
    "empty_with_format(IntArrayRef size, DimnameList? names, *, int64_t acl_format=2, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<8> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  switch (_r.idx) {
    case 0: {
      // aten::empty_with_format(int[] size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, int acl_format=2) -> Tensor
      
      auto dispatch_empty_with_format = [](at::IntArrayRef size, c10::optional<at::ScalarType> dtype, c10::optional<at::Layout> layout, c10::optional<at::Device> device, c10::optional<bool> pin_memory, int64_t acl_format) -> at::Tensor {
        torch_npu::utils::maybe_initialize_npu(device);
        pybind11::gil_scoped_release no_gil;
        RECORD_FUNCTION("empty_with_format", std::vector<c10::IValue>({}));
        return at_npu::native::NPUNativeFunctions::empty_with_format(size, dtype, layout, device, pin_memory, acl_format);
      };
      return wrap(dispatch_empty_with_format(_r.intlist(0), _r.scalartype(2), _r.layoutOptional(3), at_npu::key::parse_npu_device(_r.args[4]), _r.toBool(5), _r.toInt64(1)));
    }
    case 1: {
      // aten::empty_with_format.names(int[] size, Dimname[]? names, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, int acl_format=2) -> Tensor
      auto __names = _r.toDimnameListOptional(1);
      c10::optional<DimnameList> names = __names ? c10::make_optional(DimnameList(__names.value())) : c10::nullopt;
      auto dispatch_empty_with_format = [](at::IntArrayRef size, c10::optional<at::DimnameList> names, c10::optional<at::ScalarType> dtype, c10::optional<at::Layout> layout, c10::optional<at::Device> device, c10::optional<bool> pin_memory, int64_t acl_format) -> at::Tensor {
        torch_npu::utils::maybe_initialize_npu(device);
        pybind11::gil_scoped_release no_gil;
        RECORD_FUNCTION("empty_with_format", std::vector<c10::IValue>({}));
        return at_npu::native::NPUNativeFunctions::empty_with_format(size, names, dtype, layout, device, pin_memory, acl_format);
      };
      return wrap(dispatch_empty_with_format(_r.intlist(0), names, _r.scalartype(3), _r.layoutOptional(4), at_npu::key::parse_npu_device(_r.args[5]), _r.toBool(6), _r.toInt64(2)));
    }
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// fast_gelu
static PyObject * THPVariable_fast_gelu(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "fast_gelu(Tensor input)",
  }, /*traceable=*/true);
  torch::ParsedArgs<1> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::fast_gelu(Tensor self) -> Tensor
  
  auto dispatch_fast_gelu = [](const at::Tensor & self) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("fast_gelu", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::fast_gelu(self);
  };
  return wrap(dispatch_fast_gelu(_r.tensor(0)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// get_npu_format
static PyObject * THPVariable_get_npu_format(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "get_npu_format(Tensor input)",
  }, /*traceable=*/false);
  torch::ParsedArgs<1> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::get_npu_format(Tensor self) -> int
  
  auto dispatch_get_npu_format = [](const at::Tensor & self) -> int64_t {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("get_npu_format", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::get_npu_format(self);
  };
  return wrap(dispatch_get_npu_format(_r.tensor(0)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// get_storage_size
static PyObject * THPVariable_get_storage_size(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "get_storage_size(Tensor input)",
  }, /*traceable=*/false);
  torch::ParsedArgs<1> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::get_storage_size(Tensor self) -> int
  
  auto dispatch_get_storage_size = [](const at::Tensor & self) -> int64_t {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("get_storage_size", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::get_storage_size(self);
  };
  return wrap(dispatch_get_storage_size(_r.tensor(0)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// image_normalize
static PyObject * THPVariable_image_normalize(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "image_normalize(Tensor input, ArrayRef<double>? mean, ArrayRef<double>? variance, int64_t dtype=0)",
  }, /*traceable=*/true);
  torch::ParsedArgs<4> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::image_normalize(Tensor self, float[]? mean, float[]? variance, int dtype=0) -> Tensor
  
  auto dispatch_image_normalize = [](const at::Tensor & self, c10::optional<at::ArrayRef<double>> mean, c10::optional<at::ArrayRef<double>> variance, int64_t dtype) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("image_normalize", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::image_normalize(self, mean, variance, dtype);
  };
  return wrap(dispatch_image_normalize(_r.tensor(0), _r.doublelistOptional(1), _r.doublelistOptional(2), _r.toInt64(3)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// image_normalize_
static PyObject * THPVariable_image_normalize_(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "image_normalize_(Tensor input, ArrayRef<double>? mean, ArrayRef<double>? variance, int64_t dtype=0)",
  }, /*traceable=*/true);
  torch::ParsedArgs<4> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::image_normalize_(Tensor(a!) self, float[]? mean, float[]? variance, int dtype=0) -> Tensor(a!)
  
  auto dispatch_image_normalize_ = [](at::Tensor self, c10::optional<at::ArrayRef<double>> mean, c10::optional<at::ArrayRef<double>> variance, int64_t dtype) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("image_normalize_", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::image_normalize_(self, mean, variance, dtype);
  };
  return wrap(dispatch_image_normalize_(_r.tensor(0), _r.doublelistOptional(1), _r.doublelistOptional(2), _r.toInt64(3)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// img_to_tensor
static PyObject * THPVariable_img_to_tensor(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "img_to_tensor(Tensor input)",
  }, /*traceable=*/true);
  torch::ParsedArgs<1> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::img_to_tensor(Tensor self) -> Tensor
  
  auto dispatch_img_to_tensor = [](const at::Tensor & self) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("img_to_tensor", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::img_to_tensor(self);
  };
  return wrap(dispatch_img_to_tensor(_r.tensor(0)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_alloc_float_status
static PyObject * THPVariable_npu_alloc_float_status(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_alloc_float_status(Tensor input)",
  }, /*traceable=*/true);
  torch::ParsedArgs<1> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_alloc_float_status(Tensor self) -> Tensor
  
  auto dispatch_npu_alloc_float_status = [](const at::Tensor & self) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_alloc_float_status", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_alloc_float_status(self);
  };
  return wrap(dispatch_npu_alloc_float_status(_r.tensor(0)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_anchor_response_flags
static PyObject * THPVariable_npu_anchor_response_flags(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_anchor_response_flags(Tensor input, IntArrayRef[2] featmap_size, IntArrayRef[2] stride, int64_t num_base_anchors)",
  }, /*traceable=*/true);
  torch::ParsedArgs<4> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_anchor_response_flags(Tensor self, int[2] featmap_size, int[2] stride, int num_base_anchors) -> Tensor
  
  auto dispatch_npu_anchor_response_flags = [](const at::Tensor & self, at::IntArrayRef featmap_size, at::IntArrayRef stride, int64_t num_base_anchors) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_anchor_response_flags", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_anchor_response_flags(self, featmap_size, stride, num_base_anchors);
  };
  return wrap(dispatch_npu_anchor_response_flags(_r.tensor(0), _r.intlist(1), _r.intlist(2), _r.toInt64(3)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_apply_adam
static PyObject * THPVariable_npu_apply_adam(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_apply_adam(Scalar beta1_power, Scalar beta2_power, Scalar lr, Scalar beta1, Scalar beta2, Scalar epsilon, Tensor grad, bool? use_locking, bool? use_nesterov, *, TensorList[3] out=None)",
  }, /*traceable=*/true);
  torch::ParsedArgs<10> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  if (_r.isNone(9)) {
    // aten::npu_apply_adam(Scalar beta1_power, Scalar beta2_power, Scalar lr, Scalar beta1, Scalar beta2, Scalar epsilon, Tensor grad, bool? use_locking, bool? use_nesterov) -> (Tensor, Tensor, Tensor)
    
    auto dispatch_npu_apply_adam = [](at::Scalar beta1_power, at::Scalar beta2_power, at::Scalar lr, at::Scalar beta1, at::Scalar beta2, at::Scalar epsilon, const at::Tensor & grad, c10::optional<bool> use_locking, c10::optional<bool> use_nesterov) -> ::std::tuple<at::Tensor,at::Tensor,at::Tensor> {
      //
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_apply_adam", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_apply_adam(beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad, use_locking, use_nesterov);
    };
    return wrap(dispatch_npu_apply_adam(_r.scalar(0), _r.scalar(1), _r.scalar(2), _r.scalar(3), _r.scalar(4), _r.scalar(5), _r.tensor(6), _r.toBoolOptional(7), _r.toBoolOptional(8)));
  } else {
    // aten::npu_apply_adam.out(Scalar beta1_power, Scalar beta2_power, Scalar lr, Scalar beta1, Scalar beta2, Scalar epsilon, Tensor grad, bool? use_locking, bool? use_nesterov, *, Tensor(a!) var, Tensor(b!) m, Tensor(c!) v) -> (Tensor(a!), Tensor(b!), Tensor(c!))
    auto out = _r.tensorlist_n<3>(9);
    auto dispatch_npu_apply_adam_out = [](at::Scalar beta1_power, at::Scalar beta2_power, at::Scalar lr, at::Scalar beta1, at::Scalar beta2, at::Scalar epsilon, const at::Tensor & grad, c10::optional<bool> use_locking, c10::optional<bool> use_nesterov, at::Tensor & var, at::Tensor & m, at::Tensor & v) -> ::std::tuple<at::Tensor,at::Tensor,at::Tensor> {
      //
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_apply_adam_out", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_apply_adam_out(beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad, use_locking, use_nesterov, var, m, v);
    };
    return wrap(dispatch_npu_apply_adam_out(_r.scalar(0), _r.scalar(1), _r.scalar(2), _r.scalar(3), _r.scalar(4), _r.scalar(5), _r.tensor(6), _r.toBoolOptional(7), _r.toBoolOptional(8), out[0], out[1], out[2]));
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_batch_nms
static PyObject * THPVariable_npu_batch_nms(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_batch_nms(Tensor input, Tensor scores, double score_threshold, double iou_threshold, int64_t max_size_per_class, int64_t max_total_size, bool change_coordinate_frame=False, bool transpose_box=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<8> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_batch_nms(Tensor self, Tensor scores, float score_threshold, float iou_threshold, int max_size_per_class, int max_total_size, bool change_coordinate_frame=False, bool transpose_box=False) -> (Tensor, Tensor, Tensor, Tensor)
  
  auto dispatch_npu_batch_nms = [](const at::Tensor & self, const at::Tensor & scores, double score_threshold, double iou_threshold, int64_t max_size_per_class, int64_t max_total_size, bool change_coordinate_frame, bool transpose_box) -> ::std::tuple<at::Tensor,at::Tensor,at::Tensor,at::Tensor> {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_batch_nms", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_batch_nms(self, scores, score_threshold, iou_threshold, max_size_per_class, max_total_size, change_coordinate_frame, transpose_box);
  };
  return wrap(dispatch_npu_batch_nms(_r.tensor(0), _r.tensor(1), _r.toDouble(2), _r.toDouble(3), _r.toInt64(4), _r.toInt64(5), _r.toBool(6), _r.toBool(7)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_bert_apply_adam
static PyObject * THPVariable_npu_bert_apply_adam(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static PyStructSequence_Field NamedTuple_fields[] = { {"var", ""}, {"m", ""}, {"v", ""},  {nullptr} };
  static PyTypeObject NamedTuple;
  static bool NamedTuple_initialized = false;
  if (!NamedTuple_initialized) {
    NamedTuple_initialized = true;
    static PyStructSequence_Desc desc = { "torch.return_types.npu_bert_apply_adam", nullptr, NamedTuple_fields, 3 };
    PyStructSequence_InitType(&NamedTuple, &desc);
    NamedTuple.tp_repr = (reprfunc)torch::utils::returned_structseq_repr;
  }
  static torch::PythonArgParser parser({
    "npu_bert_apply_adam(Scalar lr, Scalar beta1, Scalar beta2, Scalar epsilon, Tensor grad, Scalar max_grad_norm, Scalar global_grad_norm, Scalar weight_decay, Scalar? step_size=None, int64_t adam_mode=0, *, TensorList[3] out=None)",
  }, /*traceable=*/true);
  torch::ParsedArgs<11> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  if (_r.isNone(10)) {
    // aten::npu_bert_apply_adam(Scalar lr, Scalar beta1, Scalar beta2, Scalar epsilon, Tensor grad, Scalar max_grad_norm, Scalar global_grad_norm, Scalar weight_decay, Scalar? step_size=None, int adam_mode=0) -> (Tensor var, Tensor m, Tensor v)
    
    auto dispatch_npu_bert_apply_adam = [](at::Scalar lr, at::Scalar beta1, at::Scalar beta2, at::Scalar epsilon, const at::Tensor & grad, at::Scalar max_grad_norm, at::Scalar global_grad_norm, at::Scalar weight_decay, c10::optional<at::Scalar> step_size, int64_t adam_mode) -> ::std::tuple<at::Tensor,at::Tensor,at::Tensor> {
      //
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_bert_apply_adam", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_bert_apply_adam(lr, beta1, beta2, epsilon, grad, max_grad_norm, global_grad_norm, weight_decay, step_size, adam_mode);
    };
    return wrap(&NamedTuple, dispatch_npu_bert_apply_adam(_r.scalar(0), _r.scalar(1), _r.scalar(2), _r.scalar(3), _r.tensor(4), _r.scalar(5), _r.scalar(6), _r.scalar(7), _r.scalarOptional(8), _r.toInt64(9)));
  } else {
    // aten::npu_bert_apply_adam.out(Scalar lr, Scalar beta1, Scalar beta2, Scalar epsilon, Tensor grad, Scalar max_grad_norm, Scalar global_grad_norm, Scalar weight_decay, Scalar? step_size=None, int adam_mode=0, *, Tensor(a!) var, Tensor(b!) m, Tensor(c!) v) -> (Tensor(a!), Tensor(b!), Tensor(c!))
    auto out = _r.tensorlist_n<3>(10);
    auto dispatch_npu_bert_apply_adam_out = [](at::Scalar lr, at::Scalar beta1, at::Scalar beta2, at::Scalar epsilon, const at::Tensor & grad, at::Scalar max_grad_norm, at::Scalar global_grad_norm, at::Scalar weight_decay, c10::optional<at::Scalar> step_size, int64_t adam_mode, at::Tensor & var, at::Tensor & m, at::Tensor & v) -> ::std::tuple<at::Tensor,at::Tensor,at::Tensor> {
      //
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_bert_apply_adam_out", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_bert_apply_adam_out(lr, beta1, beta2, epsilon, grad, max_grad_norm, global_grad_norm, weight_decay, step_size, adam_mode, var, m, v);
    };
    return wrap(dispatch_npu_bert_apply_adam_out(_r.scalar(0), _r.scalar(1), _r.scalar(2), _r.scalar(3), _r.tensor(4), _r.scalar(5), _r.scalar(6), _r.scalar(7), _r.scalarOptional(8), _r.toInt64(9), out[0], out[1], out[2]));
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_bmmV2
static PyObject * THPVariable_npu_bmmV2(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_bmmV2(Tensor input, Tensor mat2, IntArrayRef output_sizes)",
  }, /*traceable=*/true);
  torch::ParsedArgs<3> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_bmmV2(Tensor self, Tensor mat2, int[] output_sizes) -> Tensor
  
  auto dispatch_npu_bmmV2 = [](const at::Tensor & self, const at::Tensor & mat2, at::IntArrayRef output_sizes) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_bmmV2", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_bmmV2(self, mat2, output_sizes);
  };
  return wrap(dispatch_npu_bmmV2(_r.tensor(0), _r.tensor(1), _r.intlist(2)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_bounding_box_decode
static PyObject * THPVariable_npu_bounding_box_decode(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_bounding_box_decode(Tensor rois, Tensor deltas, double means0, double means1, double means2, double means3, double stds0, double stds1, double stds2, double stds3, IntArrayRef[1] max_shape, double wh_ratio_clip)",
  }, /*traceable=*/true);
  torch::ParsedArgs<12> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_bounding_box_decode(Tensor rois, Tensor deltas, float means0, float means1, float means2, float means3, float stds0, float stds1, float stds2, float stds3, int[1] max_shape, float wh_ratio_clip) -> Tensor
  
  auto dispatch_npu_bounding_box_decode = [](const at::Tensor & rois, const at::Tensor & deltas, double means0, double means1, double means2, double means3, double stds0, double stds1, double stds2, double stds3, at::IntArrayRef max_shape, double wh_ratio_clip) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_bounding_box_decode", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_bounding_box_decode(rois, deltas, means0, means1, means2, means3, stds0, stds1, stds2, stds3, max_shape, wh_ratio_clip);
  };
  return wrap(dispatch_npu_bounding_box_decode(_r.tensor(0), _r.tensor(1), _r.toDouble(2), _r.toDouble(3), _r.toDouble(4), _r.toDouble(5), _r.toDouble(6), _r.toDouble(7), _r.toDouble(8), _r.toDouble(9), _r.intlist(10), _r.toDouble(11)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_bounding_box_encode
static PyObject * THPVariable_npu_bounding_box_encode(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_bounding_box_encode(Tensor anchor_box, Tensor ground_truth_box, double means0, double means1, double means2, double means3, double stds0, double stds1, double stds2, double stds3)",
  }, /*traceable=*/true);
  torch::ParsedArgs<10> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_bounding_box_encode(Tensor anchor_box, Tensor ground_truth_box, float means0, float means1, float means2, float means3, float stds0, float stds1, float stds2, float stds3) -> Tensor
  
  auto dispatch_npu_bounding_box_encode = [](const at::Tensor & anchor_box, const at::Tensor & ground_truth_box, double means0, double means1, double means2, double means3, double stds0, double stds1, double stds2, double stds3) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_bounding_box_encode", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_bounding_box_encode(anchor_box, ground_truth_box, means0, means1, means2, means3, stds0, stds1, stds2, stds3);
  };
  return wrap(dispatch_npu_bounding_box_encode(_r.tensor(0), _r.tensor(1), _r.toDouble(2), _r.toDouble(3), _r.toDouble(4), _r.toDouble(5), _r.toDouble(6), _r.toDouble(7), _r.toDouble(8), _r.toDouble(9)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_broadcast
static PyObject * THPVariable_npu_broadcast(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_broadcast(Tensor input, IntArrayRef size, *, Tensor out=None)",
  }, /*traceable=*/true);
  torch::ParsedArgs<3> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  if (_r.isNone(2)) {
    // aten::npu_broadcast(Tensor self, int[] size) -> Tensor
    
    auto dispatch_npu_broadcast = [](const at::Tensor & self, at::IntArrayRef size) -> at::Tensor {
      //
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_broadcast", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_broadcast(self, size);
    };
    return wrap(dispatch_npu_broadcast(_r.tensor(0), _r.intlist(1)));
  } else {
    // aten::npu_broadcast.out(Tensor self, int[] size, *, Tensor(a!) out) -> Tensor(a!)
    
    auto dispatch_npu_broadcast_out = [](const at::Tensor & self, at::IntArrayRef size, at::Tensor out) -> at::Tensor {
      //
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_broadcast_out", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_broadcast_out(self, size, out);
    };
    return wrap(dispatch_npu_broadcast_out(_r.tensor(0), _r.intlist(1), _r.tensor(2)));
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_ciou
static PyObject * THPVariable_npu_ciou(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_ciou(Tensor input, Tensor gtboxes, bool trans=False, bool is_cross=True, int64_t mode=0, bool atan_sub_flag=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<6> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_ciou(Tensor self, Tensor gtboxes, bool trans=False, bool is_cross=True, int mode=0, bool atan_sub_flag=False) -> Tensor
  
  auto dispatch_npu_ciou = [](const at::Tensor & self, const at::Tensor & gtboxes, bool trans, bool is_cross, int64_t mode, bool atan_sub_flag) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_ciou", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_ciou(self, gtboxes, trans, is_cross, mode, atan_sub_flag);
  };
  return wrap(dispatch_npu_ciou(_r.tensor(0), _r.tensor(1), _r.toBool(2), _r.toBool(3), _r.toInt64(4), _r.toBool(5)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_clear_float_status
static PyObject * THPVariable_npu_clear_float_status(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_clear_float_status(Tensor input)",
  }, /*traceable=*/true);
  torch::ParsedArgs<1> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_clear_float_status(Tensor self) -> Tensor
  
  auto dispatch_npu_clear_float_status = [](const at::Tensor & self) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_clear_float_status", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_clear_float_status(self);
  };
  return wrap(dispatch_npu_clear_float_status(_r.tensor(0)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_confusion_transpose
static PyObject * THPVariable_npu_confusion_transpose(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_confusion_transpose(Tensor input, IntArrayRef perm, IntArrayRef shape, bool transpose_first)",
  }, /*traceable=*/true);
  torch::ParsedArgs<4> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_confusion_transpose(Tensor self, int[] perm, int[] shape, bool transpose_first) -> Tensor
  
  auto dispatch_npu_confusion_transpose = [](const at::Tensor & self, at::IntArrayRef perm, at::IntArrayRef shape, bool transpose_first) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_confusion_transpose", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_confusion_transpose(self, perm, shape, transpose_first);
  };
  return wrap(dispatch_npu_confusion_transpose(_r.tensor(0), _r.intlist(1), _r.intlist(2), _r.toBool(3)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_conv2d
static PyObject * THPVariable_npu_conv2d(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_conv2d(Tensor input, Tensor weight, Tensor? bias, IntArrayRef stride, IntArrayRef padding, IntArrayRef dilation, int64_t groups, *, Tensor out=None)",
  }, /*traceable=*/true);
  torch::ParsedArgs<8> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  if (_r.isNone(7)) {
    // aten::npu_conv2d(Tensor input, Tensor weight, Tensor? bias, int[] stride, int[] padding, int[] dilation, int groups) -> Tensor
    
    auto dispatch_npu_conv2d = [](const at::Tensor & input, const at::Tensor & weight, const c10::optional<at::Tensor> & bias, at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef dilation, int64_t groups) -> at::Tensor {
      //
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_conv2d", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_conv2d(input, weight, bias, stride, padding, dilation, groups);
    };
    return wrap(dispatch_npu_conv2d(_r.tensor(0), _r.tensor(1), _r.optionalTensor(2), _r.intlist(3), _r.intlist(4), _r.intlist(5), _r.toInt64(6)));
  } else {
    // aten::npu_conv2d.out(Tensor input, Tensor weight, Tensor? bias, int[] stride, int[] padding, int[] dilation, int groups, *, Tensor(a!) out) -> Tensor(a!)
    
    auto dispatch_npu_conv2d_out = [](const at::Tensor & input, const at::Tensor & weight, const c10::optional<at::Tensor> & bias, at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef dilation, int64_t groups, at::Tensor out) -> at::Tensor {
      //
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_conv2d_out", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_conv2d_out(input, weight, bias, stride, padding, dilation, groups, out);
    };
    return wrap(dispatch_npu_conv2d_out(_r.tensor(0), _r.tensor(1), _r.optionalTensor(2), _r.intlist(3), _r.intlist(4), _r.intlist(5), _r.toInt64(6), _r.tensor(7)));
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_conv3d
static PyObject * THPVariable_npu_conv3d(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_conv3d(Tensor input, Tensor weight, Tensor? bias, IntArrayRef stride, IntArrayRef padding, IntArrayRef dilation, int64_t groups, *, Tensor out=None)",
  }, /*traceable=*/true);
  torch::ParsedArgs<8> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  if (_r.isNone(7)) {
    // aten::npu_conv3d(Tensor input, Tensor weight, Tensor? bias, int[] stride, int[] padding, int[] dilation, int groups) -> Tensor
    
    auto dispatch_npu_conv3d = [](const at::Tensor & input, const at::Tensor & weight, const c10::optional<at::Tensor> & bias, at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef dilation, int64_t groups) -> at::Tensor {
      //
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_conv3d", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_conv3d(input, weight, bias, stride, padding, dilation, groups);
    };
    return wrap(dispatch_npu_conv3d(_r.tensor(0), _r.tensor(1), _r.optionalTensor(2), _r.intlist(3), _r.intlist(4), _r.intlist(5), _r.toInt64(6)));
  } else {
    // aten::npu_conv3d.out(Tensor input, Tensor weight, Tensor? bias, int[] stride, int[] padding, int[] dilation, int groups, *, Tensor(a!) out) -> Tensor(a!)
    
    auto dispatch_npu_conv3d_out = [](const at::Tensor & input, const at::Tensor & weight, const c10::optional<at::Tensor> & bias, at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef dilation, int64_t groups, at::Tensor out) -> at::Tensor {
      //
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_conv3d_out", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_conv3d_out(input, weight, bias, stride, padding, dilation, groups, out);
    };
    return wrap(dispatch_npu_conv3d_out(_r.tensor(0), _r.tensor(1), _r.optionalTensor(2), _r.intlist(3), _r.intlist(4), _r.intlist(5), _r.toInt64(6), _r.tensor(7)));
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_conv_transpose2d
static PyObject * THPVariable_npu_conv_transpose2d(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_conv_transpose2d(Tensor input, Tensor weight, Tensor? bias, IntArrayRef padding, IntArrayRef output_padding, IntArrayRef stride, IntArrayRef dilation, int64_t groups)",
  }, /*traceable=*/true);
  torch::ParsedArgs<8> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_conv_transpose2d(Tensor input, Tensor weight, Tensor? bias, int[] padding, int[] output_padding, int[] stride, int[] dilation, int groups) -> Tensor
  
  auto dispatch_npu_conv_transpose2d = [](const at::Tensor & input, const at::Tensor & weight, const c10::optional<at::Tensor> & bias, at::IntArrayRef padding, at::IntArrayRef output_padding, at::IntArrayRef stride, at::IntArrayRef dilation, int64_t groups) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_conv_transpose2d", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_conv_transpose2d(input, weight, bias, padding, output_padding, stride, dilation, groups);
  };
  return wrap(dispatch_npu_conv_transpose2d(_r.tensor(0), _r.tensor(1), _r.optionalTensor(2), _r.intlist(3), _r.intlist(4), _r.intlist(5), _r.intlist(6), _r.toInt64(7)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_convolution
static PyObject * THPVariable_npu_convolution(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_convolution(Tensor input, Tensor weight, Tensor? bias, IntArrayRef stride, IntArrayRef padding, IntArrayRef dilation, int64_t groups)",
  }, /*traceable=*/true);
  torch::ParsedArgs<7> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_convolution(Tensor input, Tensor weight, Tensor? bias, int[] stride, int[] padding, int[] dilation, int groups) -> Tensor
  
  auto dispatch_npu_convolution = [](const at::Tensor & input, const at::Tensor & weight, const c10::optional<at::Tensor> & bias, at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef dilation, int64_t groups) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_convolution", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_convolution(input, weight, bias, stride, padding, dilation, groups);
  };
  return wrap(dispatch_npu_convolution(_r.tensor(0), _r.tensor(1), _r.optionalTensor(2), _r.intlist(3), _r.intlist(4), _r.intlist(5), _r.toInt64(6)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_convolution_transpose
static PyObject * THPVariable_npu_convolution_transpose(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_convolution_transpose(Tensor input, Tensor weight, Tensor? bias, IntArrayRef padding, IntArrayRef output_padding, IntArrayRef stride, IntArrayRef dilation, int64_t groups)",
  }, /*traceable=*/true);
  torch::ParsedArgs<8> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_convolution_transpose(Tensor input, Tensor weight, Tensor? bias, int[] padding, int[] output_padding, int[] stride, int[] dilation, int groups) -> Tensor
  
  auto dispatch_npu_convolution_transpose = [](const at::Tensor & input, const at::Tensor & weight, const c10::optional<at::Tensor> & bias, at::IntArrayRef padding, at::IntArrayRef output_padding, at::IntArrayRef stride, at::IntArrayRef dilation, int64_t groups) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_convolution_transpose", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_convolution_transpose(input, weight, bias, padding, output_padding, stride, dilation, groups);
  };
  return wrap(dispatch_npu_convolution_transpose(_r.tensor(0), _r.tensor(1), _r.optionalTensor(2), _r.intlist(3), _r.intlist(4), _r.intlist(5), _r.intlist(6), _r.toInt64(7)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_deformable_conv2d
static PyObject * THPVariable_npu_deformable_conv2d(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_deformable_conv2d(Tensor input, Tensor weight, Tensor offset, Tensor? bias, IntArrayRef[2] kernel_size, IntArrayRef stride, IntArrayRef padding, IntArrayRef dilation={1,1,1,1}, int64_t groups=1, int64_t deformable_groups=1, bool modulated=True)",
  }, /*traceable=*/true);
  torch::ParsedArgs<11> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_deformable_conv2d(Tensor input, Tensor weight, Tensor offset, Tensor? bias, int[2] kernel_size, int[] stride, int[] padding, int[] dilation=[1,1,1,1], int groups=1, int deformable_groups=1, bool modulated=True) -> (Tensor, Tensor)
  
  auto dispatch_npu_deformable_conv2d = [](const at::Tensor & input, const at::Tensor & weight, const at::Tensor & offset, const c10::optional<at::Tensor> & bias, at::IntArrayRef kernel_size, at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef dilation, int64_t groups, int64_t deformable_groups, bool modulated) -> ::std::tuple<at::Tensor,at::Tensor> {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_deformable_conv2d", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_deformable_conv2d(input, weight, offset, bias, kernel_size, stride, padding, dilation, groups, deformable_groups, modulated);
  };
  return wrap(dispatch_npu_deformable_conv2d(_r.tensor(0), _r.tensor(1), _r.tensor(2), _r.optionalTensor(3), _r.intlist(4), _r.intlist(5), _r.intlist(6), _r.intlist(7), _r.toInt64(8), _r.toInt64(9), _r.toBool(10)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_deformable_conv2dbk
static PyObject * THPVariable_npu_deformable_conv2dbk(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_deformable_conv2dbk(Tensor input, Tensor grad_output, Tensor offset_out, Tensor weight, Tensor offset, IntArrayRef[2] kernel_size, IntArrayRef stride, IntArrayRef padding, IntArrayRef dilation={1,1,1,1}, int64_t groups=1, int64_t deformable_groups=1, bool modulated=True)",
  }, /*traceable=*/true);
  torch::ParsedArgs<12> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_deformable_conv2dbk(Tensor input, Tensor grad_output, Tensor offset_out, Tensor weight, Tensor offset, int[2] kernel_size, int[] stride, int[] padding, int[] dilation=[1,1,1,1], int groups=1, int deformable_groups=1, bool modulated=True) -> (Tensor, Tensor, Tensor, Tensor)
  
  auto dispatch_npu_deformable_conv2dbk = [](const at::Tensor & input, const at::Tensor & grad_output, const at::Tensor & offset_out, const at::Tensor & weight, const at::Tensor & offset, at::IntArrayRef kernel_size, at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef dilation, int64_t groups, int64_t deformable_groups, bool modulated) -> ::std::tuple<at::Tensor,at::Tensor,at::Tensor,at::Tensor> {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_deformable_conv2dbk", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_deformable_conv2dbk(input, grad_output, offset_out, weight, offset, kernel_size, stride, padding, dilation, groups, deformable_groups, modulated);
  };
  return wrap(dispatch_npu_deformable_conv2dbk(_r.tensor(0), _r.tensor(1), _r.tensor(2), _r.tensor(3), _r.tensor(4), _r.intlist(5), _r.intlist(6), _r.intlist(7), _r.intlist(8), _r.toInt64(9), _r.toInt64(10), _r.toBool(11)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_diou
static PyObject * THPVariable_npu_diou(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_diou(Tensor input, Tensor gtboxes, bool trans=False, bool is_cross=False, int64_t mode=0)",
  }, /*traceable=*/true);
  torch::ParsedArgs<5> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_diou(Tensor self, Tensor gtboxes, bool trans=False, bool is_cross=False, int mode=0) -> Tensor
  
  auto dispatch_npu_diou = [](const at::Tensor & self, const at::Tensor & gtboxes, bool trans, bool is_cross, int64_t mode) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_diou", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_diou(self, gtboxes, trans, is_cross, mode);
  };
  return wrap(dispatch_npu_diou(_r.tensor(0), _r.tensor(1), _r.toBool(2), _r.toBool(3), _r.toInt64(4)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_dropout_do_mask
static PyObject * THPVariable_npu_dropout_do_mask(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_dropout_do_mask(Tensor input, Tensor mask, double p)",
  }, /*traceable=*/true);
  torch::ParsedArgs<3> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_dropout_do_mask(Tensor self, Tensor mask, float p) -> (Tensor, Tensor)
  
  auto dispatch_npu_dropout_do_mask = [](const at::Tensor & self, const at::Tensor & mask, double p) -> ::std::tuple<at::Tensor,at::Tensor> {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_dropout_do_mask", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_dropout_do_mask(self, mask, p);
  };
  return wrap(dispatch_npu_dropout_do_mask(_r.tensor(0), _r.tensor(1), _r.toDouble(2)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_dropout_gen_mask
static PyObject * THPVariable_npu_dropout_gen_mask(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_dropout_gen_mask(IntArrayRef size, double p, *, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<7> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_dropout_gen_mask(int[] size, float p, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
  
  auto dispatch_npu_dropout_gen_mask = [](at::IntArrayRef size, double p, c10::optional<at::ScalarType> dtype, c10::optional<at::Layout> layout, c10::optional<at::Device> device, c10::optional<bool> pin_memory) -> at::Tensor {
    torch_npu::utils::maybe_initialize_npu(device);
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_dropout_gen_mask", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_dropout_gen_mask(size, p, dtype, layout, device, pin_memory);
  };
  return wrap(dispatch_npu_dropout_gen_mask(_r.intlist(0), _r.toDouble(1), _r.scalartype(2), _r.layoutOptional(3), at_npu::key::parse_npu_device(_r.args[4]), _r.toBool(5)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_dropout_with_add_softmax
static PyObject * THPVariable_npu_dropout_with_add_softmax(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_dropout_with_add_softmax(Tensor input, Tensor x1, Scalar alpha, double prob, int64_t dim)",
  }, /*traceable=*/true);
  torch::ParsedArgs<5> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_dropout_with_add_softmax(Tensor self, Tensor x1, Scalar alpha, float prob, int dim) -> (Tensor, Tensor, Tensor)
  
  auto dispatch_npu_dropout_with_add_softmax = [](const at::Tensor & self, const at::Tensor & x1, at::Scalar alpha, double prob, int64_t dim) -> ::std::tuple<at::Tensor,at::Tensor,at::Tensor> {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_dropout_with_add_softmax", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_dropout_with_add_softmax(self, x1, alpha, prob, dim);
  };
  return wrap(dispatch_npu_dropout_with_add_softmax(_r.tensor(0), _r.tensor(1), _r.scalar(2), _r.toDouble(3), _r.toInt64(4)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_dtype_cast
static PyObject * THPVariable_npu_dtype_cast(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_dtype_cast(Tensor input, ScalarType dtype)",
  }, /*traceable=*/true);
  torch::ParsedArgs<2> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_dtype_cast(Tensor self, ScalarType dtype) -> Tensor
  
  auto dispatch_npu_dtype_cast = [](const at::Tensor & self, at::ScalarType dtype) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_dtype_cast", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_dtype_cast(self, dtype);
  };
  return wrap(dispatch_npu_dtype_cast(_r.tensor(0), _r.scalartype(1)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_enque_tensor
static PyObject * THPVariable_npu_enque_tensor(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_enque_tensor(TensorList tensors, std::string format_string)",
  }, /*traceable=*/false);
  torch::ParsedArgs<2> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_enque_tensor(Tensor[] tensors, str format_string) -> ()
  
  auto dispatch_npu_enque_tensor = [](at::TensorList tensors, std::string format_string) -> void {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_enque_tensor", std::vector<c10::IValue>({}));
    at_npu::native::NPUNativeFunctions::npu_enque_tensor(tensors, format_string);
  };
  dispatch_npu_enque_tensor(_r.tensorlist(0), _r.string(1));
  Py_RETURN_NONE;
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
\
// npu_format_cast
static PyObject * THPVariable_npu_format_cast(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_format_cast(Tensor input, Tensor dst)",
    "npu_format_cast(Tensor input, int64_t acl_format)",
  }, /*traceable=*/true);
  torch::ParsedArgs<2> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  switch (_r.idx) {
    case 0: {
      // aten::npu_format_cast.Tensor(Tensor self, Tensor dst) -> Tensor
      
      auto dispatch_npu_format_cast = [](const at::Tensor & self, const at::Tensor & dst) -> at::Tensor {
        //
        pybind11::gil_scoped_release no_gil;
        RECORD_FUNCTION("npu_format_cast", std::vector<c10::IValue>({}));
        return at_npu::native::NPUNativeFunctions::npu_format_cast(self, dst);
      };
      return wrap(dispatch_npu_format_cast(_r.tensor(0), _r.tensor(1)));
    }
    case 1: {
      // aten::npu_format_cast(Tensor self, int acl_format) -> Tensor
      
      auto dispatch_npu_format_cast = [](const at::Tensor & self, int64_t acl_format) -> at::Tensor {
        //
        pybind11::gil_scoped_release no_gil;
        RECORD_FUNCTION("npu_format_cast", std::vector<c10::IValue>({}));
        return at_npu::native::NPUNativeFunctions::npu_format_cast(self, acl_format);
      };
      return wrap(dispatch_npu_format_cast(_r.tensor(0), _r.toInt64(1)));
    }
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
\
// npu_format_cast_
static PyObject * THPVariable_npu_format_cast_(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_format_cast_(Tensor input, Tensor src)",
    "npu_format_cast_(Tensor input, int64_t acl_format)",
  }, /*traceable=*/true);
  torch::ParsedArgs<2> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  switch (_r.idx) {
    case 0: {
      // aten::npu_format_cast_(Tensor(a!) self, Tensor src) -> Tensor(a!)
      
      auto dispatch_npu_format_cast_ = [](at::Tensor self, const at::Tensor & src) -> at::Tensor {
        //
        pybind11::gil_scoped_release no_gil;
        RECORD_FUNCTION("npu_format_cast_", std::vector<c10::IValue>({}));
        return at_npu::native::NPUNativeFunctions::npu_format_cast_(self, src);
      };
      return wrap(dispatch_npu_format_cast_(_r.tensor(0), _r.tensor(1)));
    }
    case 1: {
      // aten::npu_format_cast_.acl_format(Tensor(a!) self, int acl_format) -> Tensor(a!)
      
      auto dispatch_npu_format_cast_ = [](at::Tensor self, int64_t acl_format) -> at::Tensor {
        //
        pybind11::gil_scoped_release no_gil;
        RECORD_FUNCTION("npu_format_cast_", std::vector<c10::IValue>({}));
        return at_npu::native::NPUNativeFunctions::npu_format_cast_(self, acl_format);
      };
      return wrap(dispatch_npu_format_cast_(_r.tensor(0), _r.toInt64(1)));
    }
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_fused_attention_layernorm_qkv_fwd
static PyObject * THPVariable_npu_fused_attention_layernorm_qkv_fwd(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_fused_attention_layernorm_qkv_fwd(Tensor x, Tensor kernel_query, Tensor kernel_key, Tensor kernel_value, Tensor gamma, Tensor beta, Tensor bias_query=None, Tensor bias_key=None, Tensor bias_value=None, int64_t seq_len, int64_t num_heads, double eps=1e-05)",
  }, /*traceable=*/true);
  torch::ParsedArgs<12> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_fused_attention_layernorm_qkv_fwd(Tensor x, Tensor kernel_query, Tensor kernel_key, Tensor kernel_value, Tensor gamma, Tensor beta, Tensor bias_query=None, Tensor bias_key=None, Tensor bias_value=None, int seq_len, int num_heads, float eps=1e-05) -> Tensor[]
  
  auto dispatch_npu_fused_attention_layernorm_qkv_fwd = [](const at::Tensor & x, const at::Tensor & kernel_query, const at::Tensor & kernel_key, const at::Tensor & kernel_value, const at::Tensor & gamma, const at::Tensor & beta, const at::Tensor & bias_query, const at::Tensor & bias_key, const at::Tensor & bias_value, int64_t seq_len, int64_t num_heads, double eps) -> ::std::vector<at::Tensor> {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_fused_attention_layernorm_qkv_fwd", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_fused_attention_layernorm_qkv_fwd(x, kernel_query, kernel_key, kernel_value, gamma, beta, bias_query, bias_key, bias_value, seq_len, num_heads, eps);
  };
  return wrap(dispatch_npu_fused_attention_layernorm_qkv_fwd(_r.tensor(0), _r.tensor(1), _r.tensor(2), _r.tensor(3), _r.tensor(4), _r.tensor(5), _r.tensor(6), _r.tensor(7), _r.tensor(8), _r.toInt64(9), _r.toInt64(10), _r.toDouble(11)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_fused_attention_qkv_grad
static PyObject * THPVariable_npu_fused_attention_qkv_grad(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_fused_attention_qkv_grad(Tensor grad_output_query, Tensor grad_output_key, Tensor grad_output_value, Tensor query_kernel, Tensor key_kernel, Tensor value_kernel, Tensor hidden_states, Tensor grad_output_ln)",
  }, /*traceable=*/true);
  torch::ParsedArgs<8> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_fused_attention_qkv_grad(Tensor grad_output_query, Tensor grad_output_key, Tensor grad_output_value, Tensor query_kernel, Tensor key_kernel, Tensor value_kernel, Tensor hidden_states, Tensor grad_output_ln) -> Tensor[]
  
  auto dispatch_npu_fused_attention_qkv_grad = [](const at::Tensor & grad_output_query, const at::Tensor & grad_output_key, const at::Tensor & grad_output_value, const at::Tensor & query_kernel, const at::Tensor & key_kernel, const at::Tensor & value_kernel, const at::Tensor & hidden_states, const at::Tensor & grad_output_ln) -> ::std::vector<at::Tensor> {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_fused_attention_qkv_grad", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_fused_attention_qkv_grad(grad_output_query, grad_output_key, grad_output_value, query_kernel, key_kernel, value_kernel, hidden_states, grad_output_ln);
  };
  return wrap(dispatch_npu_fused_attention_qkv_grad(_r.tensor(0), _r.tensor(1), _r.tensor(2), _r.tensor(3), _r.tensor(4), _r.tensor(5), _r.tensor(6), _r.tensor(7)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_fused_attention_score
static PyObject * THPVariable_npu_fused_attention_score(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_fused_attention_score(Tensor query_layer, Tensor key_layer, Tensor value_layer, Tensor attention_mask, Scalar scale, double keep_prob, bool query_transpose=False, bool key_transpose=False, bool bmm_score_transpose_a=False, bool bmm_score_transpose_b=False, bool value_transpose=False, bool dx_transpose=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<12> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_fused_attention_score(Tensor query_layer, Tensor key_layer, Tensor value_layer, Tensor attention_mask, Scalar scale, float keep_prob, bool query_transpose=False, bool key_transpose=False, bool bmm_score_transpose_a=False, bool bmm_score_transpose_b=False, bool value_transpose=False, bool dx_transpose=False) -> Tensor
  
  auto dispatch_npu_fused_attention_score = [](const at::Tensor & query_layer, const at::Tensor & key_layer, const at::Tensor & value_layer, const at::Tensor & attention_mask, at::Scalar scale, double keep_prob, bool query_transpose, bool key_transpose, bool bmm_score_transpose_a, bool bmm_score_transpose_b, bool value_transpose, bool dx_transpose) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_fused_attention_score", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_fused_attention_score(query_layer, key_layer, value_layer, attention_mask, scale, keep_prob, query_transpose, key_transpose, bmm_score_transpose_a, bmm_score_transpose_b, value_transpose, dx_transpose);
  };
  return wrap(dispatch_npu_fused_attention_score(_r.tensor(0), _r.tensor(1), _r.tensor(2), _r.tensor(3), _r.scalar(4), _r.toDouble(5), _r.toBool(6), _r.toBool(7), _r.toBool(8), _r.toBool(9), _r.toBool(10), _r.toBool(11)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_fused_attention_score_fwd
static PyObject * THPVariable_npu_fused_attention_score_fwd(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_fused_attention_score_fwd(Tensor query_layer, Tensor key_layer, Tensor value_layer, Tensor attention_mask, Scalar scale, double keep_prob, bool query_transpose=False, bool key_transpose=False, bool bmm_score_transpose_a=False, bool bmm_score_transpose_b=False, bool value_transpose=False, bool dx_transpose=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<12> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_fused_attention_score_fwd(Tensor query_layer, Tensor key_layer, Tensor value_layer, Tensor attention_mask, Scalar scale, float keep_prob, bool query_transpose=False, bool key_transpose=False, bool bmm_score_transpose_a=False, bool bmm_score_transpose_b=False, bool value_transpose=False, bool dx_transpose=False) -> (Tensor, Tensor, Tensor)
  
  auto dispatch_npu_fused_attention_score_fwd = [](const at::Tensor & query_layer, const at::Tensor & key_layer, const at::Tensor & value_layer, const at::Tensor & attention_mask, at::Scalar scale, double keep_prob, bool query_transpose, bool key_transpose, bool bmm_score_transpose_a, bool bmm_score_transpose_b, bool value_transpose, bool dx_transpose) -> ::std::tuple<at::Tensor,at::Tensor,at::Tensor> {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_fused_attention_score_fwd", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_fused_attention_score_fwd(query_layer, key_layer, value_layer, attention_mask, scale, keep_prob, query_transpose, key_transpose, bmm_score_transpose_a, bmm_score_transpose_b, value_transpose, dx_transpose);
  };
  return wrap(dispatch_npu_fused_attention_score_fwd(_r.tensor(0), _r.tensor(1), _r.tensor(2), _r.tensor(3), _r.scalar(4), _r.toDouble(5), _r.toBool(6), _r.toBool(7), _r.toBool(8), _r.toBool(9), _r.toBool(10), _r.toBool(11)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_fused_attention_score_grad
static PyObject * THPVariable_npu_fused_attention_score_grad(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_fused_attention_score_grad(Tensor grad_output, Tensor softmax_output, Tensor query_layer, Tensor key_layer, Tensor value_layer, Tensor mask, Scalar scale, double keep_prob, bool query_transpose=False, bool key_transpose=False, bool value_transpose=False, bool dx_transpose=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<12> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_fused_attention_score_grad(Tensor grad_output, Tensor softmax_output, Tensor query_layer, Tensor key_layer, Tensor value_layer, Tensor mask, Scalar scale, float keep_prob, bool query_transpose=False, bool key_transpose=False, bool value_transpose=False, bool dx_transpose=False) -> (Tensor, Tensor, Tensor)
  
  auto dispatch_npu_fused_attention_score_grad = [](const at::Tensor & grad_output, const at::Tensor & softmax_output, const at::Tensor & query_layer, const at::Tensor & key_layer, const at::Tensor & value_layer, const at::Tensor & mask, at::Scalar scale, double keep_prob, bool query_transpose, bool key_transpose, bool value_transpose, bool dx_transpose) -> ::std::tuple<at::Tensor,at::Tensor,at::Tensor> {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_fused_attention_score_grad", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_fused_attention_score_grad(grad_output, softmax_output, query_layer, key_layer, value_layer, mask, scale, keep_prob, query_transpose, key_transpose, value_transpose, dx_transpose);
  };
  return wrap(dispatch_npu_fused_attention_score_grad(_r.tensor(0), _r.tensor(1), _r.tensor(2), _r.tensor(3), _r.tensor(4), _r.tensor(5), _r.scalar(6), _r.toDouble(7), _r.toBool(8), _r.toBool(9), _r.toBool(10), _r.toBool(11)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_get_float_status
static PyObject * THPVariable_npu_get_float_status(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_get_float_status(Tensor input)",
  }, /*traceable=*/true);
  torch::ParsedArgs<1> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_get_float_status(Tensor self) -> Tensor
  
  auto dispatch_npu_get_float_status = [](const at::Tensor & self) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_get_float_status", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_get_float_status(self);
  };
  return wrap(dispatch_npu_get_float_status(_r.tensor(0)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_giou
static PyObject * THPVariable_npu_giou(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_giou(Tensor input, Tensor gtboxes, bool trans=False, bool is_cross=False, int64_t mode=0)",
  }, /*traceable=*/true);
  torch::ParsedArgs<5> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_giou(Tensor self, Tensor gtboxes, bool trans=False, bool is_cross=False, int mode=0) -> Tensor
  
  auto dispatch_npu_giou = [](const at::Tensor & self, const at::Tensor & gtboxes, bool trans, bool is_cross, int64_t mode) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_giou", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_giou(self, gtboxes, trans, is_cross, mode);
  };
  return wrap(dispatch_npu_giou(_r.tensor(0), _r.tensor(1), _r.toBool(2), _r.toBool(3), _r.toInt64(4)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_grid_assign_positive
static PyObject * THPVariable_npu_grid_assign_positive(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_grid_assign_positive(Tensor input, Tensor overlaps, Tensor box_responsible_flags, Tensor max_overlaps, Tensor argmax_overlaps, Tensor gt_max_overlaps, Tensor gt_argmax_overlaps, int64_t num_gts, double pos_iou_thr, double min_pos_iou, bool gt_max_assign_all)",
  }, /*traceable=*/true);
  torch::ParsedArgs<11> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_grid_assign_positive(Tensor self, Tensor overlaps, Tensor box_responsible_flags, Tensor max_overlaps, Tensor argmax_overlaps, Tensor gt_max_overlaps, Tensor gt_argmax_overlaps, int num_gts, float pos_iou_thr, float min_pos_iou, bool gt_max_assign_all) -> Tensor
  
  auto dispatch_npu_grid_assign_positive = [](const at::Tensor & self, const at::Tensor & overlaps, const at::Tensor & box_responsible_flags, const at::Tensor & max_overlaps, const at::Tensor & argmax_overlaps, const at::Tensor & gt_max_overlaps, const at::Tensor & gt_argmax_overlaps, int64_t num_gts, double pos_iou_thr, double min_pos_iou, bool gt_max_assign_all) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_grid_assign_positive", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_grid_assign_positive(self, overlaps, box_responsible_flags, max_overlaps, argmax_overlaps, gt_max_overlaps, gt_argmax_overlaps, num_gts, pos_iou_thr, min_pos_iou, gt_max_assign_all);
  };
  return wrap(dispatch_npu_grid_assign_positive(_r.tensor(0), _r.tensor(1), _r.tensor(2), _r.tensor(3), _r.tensor(4), _r.tensor(5), _r.tensor(6), _r.toInt64(7), _r.toDouble(8), _r.toDouble(9), _r.toBool(10)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_gru
static PyObject * THPVariable_npu_gru(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_gru(Tensor input, Tensor hx, Tensor weight_input, Tensor weight_hidden, Tensor bias_input, Tensor bias_hidden, Tensor seq_length, bool has_biases, int64_t num_layers, double dropout, bool train, bool bidirectional, bool batch_first)",
  }, /*traceable=*/true);
  torch::ParsedArgs<13> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_gru(Tensor input, Tensor hx, Tensor weight_input, Tensor weight_hidden, Tensor bias_input, Tensor bias_hidden, Tensor seq_length, bool has_biases, int num_layers, float dropout, bool train, bool bidirectional, bool batch_first) -> Tensor[]
  
  auto dispatch_npu_gru = [](const at::Tensor & input, const at::Tensor & hx, const at::Tensor & weight_input, const at::Tensor & weight_hidden, const at::Tensor & bias_input, const at::Tensor & bias_hidden, const at::Tensor & seq_length, bool has_biases, int64_t num_layers, double dropout, bool train, bool bidirectional, bool batch_first) -> ::std::vector<at::Tensor> {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_gru", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_gru(input, hx, weight_input, weight_hidden, bias_input, bias_hidden, seq_length, has_biases, num_layers, dropout, train, bidirectional, batch_first);
  };
  return wrap(dispatch_npu_gru(_r.tensor(0), _r.tensor(1), _r.tensor(2), _r.tensor(3), _r.tensor(4), _r.tensor(5), _r.tensor(6), _r.toBool(7), _r.toInt64(8), _r.toDouble(9), _r.toBool(10), _r.toBool(11), _r.toBool(12)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_hcom_allreduce
static PyObject * THPVariable_npu_hcom_allreduce(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_hcom_allreduce(Tensor input, std::string reduction, std::string group, int64_t fusion, int64_t fusion_id, double alpha, double beta, int64_t? hccl_comm, *, Tensor out=None)",
  }, /*traceable=*/true);
  torch::ParsedArgs<9> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  if (_r.isNone(8)) {
    // aten::npu_hcom_allreduce(Tensor self, str reduction, str group, int fusion, int fusion_id, float alpha, float beta, int? hccl_comm) -> Tensor
    
    auto dispatch_npu_hcom_allreduce = [](const at::Tensor & self, std::string reduction, std::string group, int64_t fusion, int64_t fusion_id, double alpha, double beta, c10::optional<int64_t> hccl_comm) -> at::Tensor {
      //
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_hcom_allreduce", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_hcom_allreduce(self, reduction, group, fusion, fusion_id, alpha, beta, hccl_comm);
    };
    return wrap(dispatch_npu_hcom_allreduce(_r.tensor(0), _r.string(1), _r.string(2), _r.toInt64(3), _r.toInt64(4), _r.toDouble(5), _r.toDouble(6), _r.toInt64Optional(7)));
  } else {
    // aten::npu_hcom_allreduce.out(Tensor self, str reduction, str group, int fusion, int fusion_id, float alpha, float beta, int? hccl_comm, *, Tensor(a!) out) -> Tensor(a!)
    
    auto dispatch_npu_hcom_allreduce_out = [](const at::Tensor & self, std::string reduction, std::string group, int64_t fusion, int64_t fusion_id, double alpha, double beta, c10::optional<int64_t> hccl_comm, at::Tensor out) -> at::Tensor {
      //
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_hcom_allreduce_out", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_hcom_allreduce_out(self, reduction, group, fusion, fusion_id, alpha, beta, hccl_comm, out);
    };
    return wrap(dispatch_npu_hcom_allreduce_out(_r.tensor(0), _r.string(1), _r.string(2), _r.toInt64(3), _r.toInt64(4), _r.toDouble(5), _r.toDouble(6), _r.toInt64Optional(7), _r.tensor(8)));
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_ifmr
static PyObject * THPVariable_npu_ifmr(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_ifmr(Tensor data, Tensor data_min, Tensor data_max, Tensor cumsum, double min_percentile, double max_percentile, double search_start, double search_end, double search_step, bool with_offset)",
  }, /*traceable=*/true);
  torch::ParsedArgs<10> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_ifmr(Tensor data, Tensor data_min, Tensor data_max, Tensor cumsum, float min_percentile, float max_percentile, float search_start, float search_end, float search_step, bool with_offset) -> (Tensor, Tensor)
  
  auto dispatch_npu_ifmr = [](const at::Tensor & data, const at::Tensor & data_min, const at::Tensor & data_max, const at::Tensor & cumsum, double min_percentile, double max_percentile, double search_start, double search_end, double search_step, bool with_offset) -> ::std::tuple<at::Tensor,at::Tensor> {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_ifmr", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_ifmr(data, data_min, data_max, cumsum, min_percentile, max_percentile, search_start, search_end, search_step, with_offset);
  };
  return wrap(dispatch_npu_ifmr(_r.tensor(0), _r.tensor(1), _r.tensor(2), _r.tensor(3), _r.toDouble(4), _r.toDouble(5), _r.toDouble(6), _r.toDouble(7), _r.toDouble(8), _r.toBool(9)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_indexing
static PyObject * THPVariable_npu_indexing(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_indexing(Tensor input, IntArrayRef begin, IntArrayRef end, IntArrayRef strides, int64_t begin_mask=0, int64_t end_mask=0, int64_t ellipsis_mask=0, int64_t new_axis_mask=0, int64_t shrink_axis_mask=0, *, Tensor out=None)",
  }, /*traceable=*/true);
  torch::ParsedArgs<10> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  if (_r.isNone(9)) {
    // aten::npu_indexing(Tensor self, int[] begin, int[] end, int[] strides, int begin_mask=0, int end_mask=0, int ellipsis_mask=0, int new_axis_mask=0, int shrink_axis_mask=0) -> Tensor
    
    auto dispatch_npu_indexing = [](const at::Tensor & self, at::IntArrayRef begin, at::IntArrayRef end, at::IntArrayRef strides, int64_t begin_mask, int64_t end_mask, int64_t ellipsis_mask, int64_t new_axis_mask, int64_t shrink_axis_mask) -> at::Tensor {
      //
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_indexing", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_indexing(self, begin, end, strides, begin_mask, end_mask, ellipsis_mask, new_axis_mask, shrink_axis_mask);
    };
    return wrap(dispatch_npu_indexing(_r.tensor(0), _r.intlist(1), _r.intlist(2), _r.intlist(3), _r.toInt64(4), _r.toInt64(5), _r.toInt64(6), _r.toInt64(7), _r.toInt64(8)));
  } else {
    // aten::npu_indexing.out(Tensor self, int[] begin, int[] end, int[] strides, int begin_mask=0, int end_mask=0, int ellipsis_mask=0, int new_axis_mask=0, int shrink_axis_mask=0, *, Tensor(a!) out) -> Tensor(a!)
    
    auto dispatch_npu_indexing_out = [](const at::Tensor & self, at::IntArrayRef begin, at::IntArrayRef end, at::IntArrayRef strides, int64_t begin_mask, int64_t end_mask, int64_t ellipsis_mask, int64_t new_axis_mask, int64_t shrink_axis_mask, at::Tensor out) -> at::Tensor {
      //
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_indexing_out", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_indexing_out(self, begin, end, strides, begin_mask, end_mask, ellipsis_mask, new_axis_mask, shrink_axis_mask, out);
    };
    return wrap(dispatch_npu_indexing_out(_r.tensor(0), _r.intlist(1), _r.intlist(2), _r.intlist(3), _r.toInt64(4), _r.toInt64(5), _r.toInt64(6), _r.toInt64(7), _r.toInt64(8), _r.tensor(9)));
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_iou
static PyObject * THPVariable_npu_iou(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_iou(Tensor bboxes, Tensor gtboxes, int64_t mode=0)",
  }, /*traceable=*/true);
  torch::ParsedArgs<3> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_iou(Tensor bboxes, Tensor gtboxes, int mode=0) -> Tensor
  
  auto dispatch_npu_iou = [](const at::Tensor & bboxes, const at::Tensor & gtboxes, int64_t mode) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_iou", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_iou(bboxes, gtboxes, mode);
  };
  return wrap(dispatch_npu_iou(_r.tensor(0), _r.tensor(1), _r.toInt64(2)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_layer_norm_eval
static PyObject * THPVariable_npu_layer_norm_eval(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_layer_norm_eval(Tensor input, IntArrayRef normalized_shape, Tensor? weight=None, Tensor? bias=None, double eps=1e-05)",
  }, /*traceable=*/true);
  torch::ParsedArgs<5> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_layer_norm_eval(Tensor input, int[] normalized_shape, Tensor? weight=None, Tensor? bias=None, float eps=1e-05) -> Tensor
  
  auto dispatch_npu_layer_norm_eval = [](const at::Tensor & input, at::IntArrayRef normalized_shape, const c10::optional<at::Tensor> & weight, const c10::optional<at::Tensor> & bias, double eps) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_layer_norm_eval", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_layer_norm_eval(input, normalized_shape, weight, bias, eps);
  };
  return wrap(dispatch_npu_layer_norm_eval(_r.tensor(0), _r.intlist(1), _r.optionalTensor(2), _r.optionalTensor(3), _r.toDouble(4)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_layernorm_grad
static PyObject * THPVariable_npu_layernorm_grad(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_layernorm_grad(Tensor grad_out, Tensor input, IntArrayRef normalized_shape, Tensor mean, Tensor rstd, Tensor? weight, Tensor? bias)",
  }, /*traceable=*/true);
  torch::ParsedArgs<7> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_layernorm_grad(Tensor grad_out, Tensor input, int[] normalized_shape, Tensor mean, Tensor rstd, Tensor? weight, Tensor? bias) -> (Tensor, Tensor, Tensor)
  
  auto dispatch_npu_layernorm_grad = [](const at::Tensor & grad_out, const at::Tensor & input, at::IntArrayRef normalized_shape, const at::Tensor & mean, const at::Tensor & rstd, const c10::optional<at::Tensor> & weight, const c10::optional<at::Tensor> & bias) -> ::std::tuple<at::Tensor,at::Tensor,at::Tensor> {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_layernorm_grad", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_layernorm_grad(grad_out, input, normalized_shape, mean, rstd, weight, bias);
  };
  return wrap(dispatch_npu_layernorm_grad(_r.tensor(0), _r.tensor(1), _r.intlist(2), _r.tensor(3), _r.tensor(4), _r.optionalTensor(5), _r.optionalTensor(6)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_linear
static PyObject * THPVariable_npu_linear(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_linear(Tensor input, Tensor weight, Tensor? bias=None)",
  }, /*traceable=*/true);
  torch::ParsedArgs<3> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_linear(Tensor input, Tensor weight, Tensor? bias=None) -> Tensor
  
  auto dispatch_npu_linear = [](const at::Tensor & input, const at::Tensor & weight, const c10::optional<at::Tensor> & bias) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_linear", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_linear(input, weight, bias);
  };
  return wrap(dispatch_npu_linear(_r.tensor(0), _r.tensor(1), _r.optionalTensor(2)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_lstm
static PyObject * THPVariable_npu_lstm(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_lstm(Tensor input, Tensor weight, Tensor bias, Tensor seqMask, Tensor h, Tensor c, bool has_biases, int64_t num_layers, double dropout, bool train, bool bidirectional, bool batch_first, bool flagSeq, bool direction)",
  }, /*traceable=*/true);
  torch::ParsedArgs<14> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_lstm(Tensor input, Tensor weight, Tensor bias, Tensor seqMask, Tensor h, Tensor c, bool has_biases, int num_layers, float dropout, bool train, bool bidirectional, bool batch_first, bool flagSeq, bool direction) -> Tensor[]
  
  auto dispatch_npu_lstm = [](const at::Tensor & input, const at::Tensor & weight, const at::Tensor & bias, const at::Tensor & seqMask, const at::Tensor & h, const at::Tensor & c, bool has_biases, int64_t num_layers, double dropout, bool train, bool bidirectional, bool batch_first, bool flagSeq, bool direction) -> ::std::vector<at::Tensor> {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_lstm", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_lstm(input, weight, bias, seqMask, h, c, has_biases, num_layers, dropout, train, bidirectional, batch_first, flagSeq, direction);
  };
  return wrap(dispatch_npu_lstm(_r.tensor(0), _r.tensor(1), _r.tensor(2), _r.tensor(3), _r.tensor(4), _r.tensor(5), _r.toBool(6), _r.toInt64(7), _r.toDouble(8), _r.toBool(9), _r.toBool(10), _r.toBool(11), _r.toBool(12), _r.toBool(13)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_lstm_cell
static PyObject * THPVariable_npu_lstm_cell(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_lstm_cell(Tensor input, Tensor w_ih, Tensor w_hh, Tensor h, Tensor c, Tensor? b_ih=None, Tensor? b_hh=None)",
  }, /*traceable=*/true);
  torch::ParsedArgs<7> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_lstm_cell(Tensor input, Tensor w_ih, Tensor w_hh, Tensor h, Tensor c, Tensor? b_ih=None, Tensor? b_hh=None) -> Tensor[]
  
  auto dispatch_npu_lstm_cell = [](const at::Tensor & input, const at::Tensor & w_ih, const at::Tensor & w_hh, const at::Tensor & h, const at::Tensor & c, const c10::optional<at::Tensor> & b_ih, const c10::optional<at::Tensor> & b_hh) -> ::std::vector<at::Tensor> {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_lstm_cell", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_lstm_cell(input, w_ih, w_hh, h, c, b_ih, b_hh);
  };
  return wrap(dispatch_npu_lstm_cell(_r.tensor(0), _r.tensor(1), _r.tensor(2), _r.tensor(3), _r.tensor(4), _r.optionalTensor(5), _r.optionalTensor(6)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_masked_fill_range
static PyObject * THPVariable_npu_masked_fill_range(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_masked_fill_range(Tensor input, Tensor start, Tensor end, Tensor value, int64_t axis=-1)",
  }, /*traceable=*/true);
  torch::ParsedArgs<5> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_masked_fill_range(Tensor self, Tensor start, Tensor end, Tensor value, int axis=-1) -> Tensor
  
  auto dispatch_npu_masked_fill_range = [](const at::Tensor & self, const at::Tensor & start, const at::Tensor & end, const at::Tensor & value, int64_t axis) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_masked_fill_range", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_masked_fill_range(self, start, end, value, axis);
  };
  return wrap(dispatch_npu_masked_fill_range(_r.tensor(0), _r.tensor(1), _r.tensor(2), _r.tensor(3), _r.toInt64(4)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
\
// npu_max
static PyObject * THPVariable_npu_max(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static PyStructSequence_Field NamedTuple_fields[] = { {"values", ""}, {"indices", ""},  {nullptr} };
  static PyTypeObject NamedTuple;
  static bool NamedTuple_initialized = false;
  if (!NamedTuple_initialized) {
    NamedTuple_initialized = true;
    static PyStructSequence_Desc desc = { "torch.return_types.npu_max", nullptr, NamedTuple_fields, 2 };
    PyStructSequence_InitType(&NamedTuple, &desc);
    NamedTuple.tp_repr = (reprfunc)torch::utils::returned_structseq_repr;
  }
  static torch::PythonArgParser parser({
    "npu_max(Tensor input, int64_t dim, bool keepdim=False)",
    "npu_max(Tensor input, Dimname dim, bool keepdim=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<3> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  switch (_r.idx) {
    case 0: {
      // aten::npu_max.dim(Tensor self, int dim, bool keepdim=False) -> (Tensor values, Tensor indices)
      
      auto dispatch_npu_max = [](const at::Tensor & self, int64_t dim, bool keepdim) -> ::std::tuple<at::Tensor,at::Tensor> {
        //
        pybind11::gil_scoped_release no_gil;
        RECORD_FUNCTION("npu_max", std::vector<c10::IValue>({}));
        return at_npu::native::NPUNativeFunctions::npu_max(self, dim, keepdim);
      };
      return wrap(&NamedTuple, dispatch_npu_max(_r.tensor(0), _r.toInt64(1), _r.toBool(2)));
    }
    case 1: {
      // aten::npu_max.names_dim(Tensor self, Dimname dim, bool keepdim=False) -> (Tensor values, Tensor indices)
      
      auto dispatch_npu_max = [](const at::Tensor & self, at::Dimname dim, bool keepdim) -> ::std::tuple<at::Tensor,at::Tensor> {
        //
        pybind11::gil_scoped_release no_gil;
        RECORD_FUNCTION("npu_max", std::vector<c10::IValue>({}));
        return at_npu::native::NPUNativeFunctions::npu_max(self, dim, keepdim);
      };
      return wrap(&NamedTuple, dispatch_npu_max(_r.tensor(0), _r.dimname(1), _r.toBool(2)));
    }
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
\
// npu_min
static PyObject * THPVariable_npu_min(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static PyStructSequence_Field NamedTuple_fields[] = { {"values", ""}, {"indices", ""},  {nullptr} };
  static PyTypeObject NamedTuple;
  static bool NamedTuple_initialized = false;
  if (!NamedTuple_initialized) {
    NamedTuple_initialized = true;
    static PyStructSequence_Desc desc = { "torch.return_types.npu_min", nullptr, NamedTuple_fields, 2 };
    PyStructSequence_InitType(&NamedTuple, &desc);
    NamedTuple.tp_repr = (reprfunc)torch::utils::returned_structseq_repr;
  }
  static torch::PythonArgParser parser({
    "npu_min(Tensor input, int64_t dim, bool keepdim=False)",
    "npu_min(Tensor input, Dimname dim, bool keepdim=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<3> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  switch (_r.idx) {
    case 0: {
      // aten::npu_min.dim(Tensor self, int dim, bool keepdim=False) -> (Tensor values, Tensor indices)
      
      auto dispatch_npu_min = [](const at::Tensor & self, int64_t dim, bool keepdim) -> ::std::tuple<at::Tensor,at::Tensor> {
        //
        pybind11::gil_scoped_release no_gil;
        RECORD_FUNCTION("npu_min", std::vector<c10::IValue>({}));
        return at_npu::native::NPUNativeFunctions::npu_min(self, dim, keepdim);
      };
      return wrap(&NamedTuple, dispatch_npu_min(_r.tensor(0), _r.toInt64(1), _r.toBool(2)));
    }
    case 1: {
      // aten::npu_min.names_dim(Tensor self, Dimname dim, bool keepdim=False) -> (Tensor values, Tensor indices)
      
      auto dispatch_npu_min = [](const at::Tensor & self, at::Dimname dim, bool keepdim) -> ::std::tuple<at::Tensor,at::Tensor> {
        //
        pybind11::gil_scoped_release no_gil;
        RECORD_FUNCTION("npu_min", std::vector<c10::IValue>({}));
        return at_npu::native::NPUNativeFunctions::npu_min(self, dim, keepdim);
      };
      return wrap(&NamedTuple, dispatch_npu_min(_r.tensor(0), _r.dimname(1), _r.toBool(2)));
    }
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_mish
static PyObject * THPVariable_npu_mish(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_mish(Tensor input)",
  }, /*traceable=*/true);
  torch::ParsedArgs<1> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_mish(Tensor self) -> Tensor
  
  auto dispatch_npu_mish = [](const at::Tensor & self) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_mish", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_mish(self);
  };
  return wrap(dispatch_npu_mish(_r.tensor(0)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_multi_head_attention
static PyObject * THPVariable_npu_multi_head_attention(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_multi_head_attention(Tensor query, Tensor key, Tensor value, Tensor query_weight, Tensor key_weight, Tensor value_weight, Tensor attn_mask, Tensor out_proj_weight, Tensor? query_bias, Tensor? key_bias, Tensor? value_bias, Tensor? out_proj_bias, Tensor? dropout_mask, int64_t attn_head_num, int64_t attn_dim_per_head, int64_t src_len, int64_t tgt_len, double dropout_prob, bool softmax_use_float)",
  }, /*traceable=*/true);
  torch::ParsedArgs<19> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_multi_head_attention(Tensor query, Tensor key, Tensor value, Tensor query_weight, Tensor key_weight, Tensor value_weight, Tensor attn_mask, Tensor out_proj_weight, Tensor? query_bias, Tensor? key_bias, Tensor? value_bias, Tensor? out_proj_bias, Tensor? dropout_mask, int attn_head_num, int attn_dim_per_head, int src_len, int tgt_len, float dropout_prob, bool softmax_use_float) -> Tensor[]
  
  auto dispatch_npu_multi_head_attention = [](const at::Tensor & query, const at::Tensor & key, const at::Tensor & value, const at::Tensor & query_weight, const at::Tensor & key_weight, const at::Tensor & value_weight, const at::Tensor & attn_mask, const at::Tensor & out_proj_weight, const c10::optional<at::Tensor> & query_bias, const c10::optional<at::Tensor> & key_bias, const c10::optional<at::Tensor> & value_bias, const c10::optional<at::Tensor> & out_proj_bias, const c10::optional<at::Tensor> & dropout_mask, int64_t attn_head_num, int64_t attn_dim_per_head, int64_t src_len, int64_t tgt_len, double dropout_prob, bool softmax_use_float) -> ::std::vector<at::Tensor> {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_multi_head_attention", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_multi_head_attention(query, key, value, query_weight, key_weight, value_weight, attn_mask, out_proj_weight, query_bias, key_bias, value_bias, out_proj_bias, dropout_mask, attn_head_num, attn_dim_per_head, src_len, tgt_len, dropout_prob, softmax_use_float);
  };
  return wrap(dispatch_npu_multi_head_attention(_r.tensor(0), _r.tensor(1), _r.tensor(2), _r.tensor(3), _r.tensor(4), _r.tensor(5), _r.tensor(6), _r.tensor(7), _r.optionalTensor(8), _r.optionalTensor(9), _r.optionalTensor(10), _r.optionalTensor(11), _r.optionalTensor(12), _r.toInt64(13), _r.toInt64(14), _r.toInt64(15), _r.toInt64(16), _r.toDouble(17), _r.toBool(18)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_nms_rotated
static PyObject * THPVariable_npu_nms_rotated(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_nms_rotated(Tensor input, Tensor scores, double iou_threshold, double scores_threshold=0, int64_t max_output_size=-1, int64_t mode=0)",
  }, /*traceable=*/true);
  torch::ParsedArgs<6> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_nms_rotated(Tensor self, Tensor scores, float iou_threshold, float scores_threshold=0, int max_output_size=-1, int mode=0) -> (Tensor, Tensor)
  
  auto dispatch_npu_nms_rotated = [](const at::Tensor & self, const at::Tensor & scores, double iou_threshold, double scores_threshold, int64_t max_output_size, int64_t mode) -> ::std::tuple<at::Tensor,at::Tensor> {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_nms_rotated", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_nms_rotated(self, scores, iou_threshold, scores_threshold, max_output_size, mode);
  };
  return wrap(dispatch_npu_nms_rotated(_r.tensor(0), _r.tensor(1), _r.toDouble(2), _r.toDouble(3), _r.toInt64(4), _r.toInt64(5)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_nms_v4
static PyObject * THPVariable_npu_nms_v4(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_nms_v4(Tensor input, Tensor scores, Scalar max_output_size, Tensor iou_threshold, Tensor scores_threshold, bool pad_to_max_output_size=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<6> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_nms_v4(Tensor self, Tensor scores, Scalar max_output_size, Tensor iou_threshold, Tensor scores_threshold, bool pad_to_max_output_size=False) -> (Tensor, Tensor)
  
  auto dispatch_npu_nms_v4 = [](const at::Tensor & self, const at::Tensor & scores, at::Scalar max_output_size, const at::Tensor & iou_threshold, const at::Tensor & scores_threshold, bool pad_to_max_output_size) -> ::std::tuple<at::Tensor,at::Tensor> {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_nms_v4", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_nms_v4(self, scores, max_output_size, iou_threshold, scores_threshold, pad_to_max_output_size);
  };
  return wrap(dispatch_npu_nms_v4(_r.tensor(0), _r.tensor(1), _r.scalar(2), _r.tensor(3), _r.tensor(4), _r.toBool(5)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_nms_with_mask
static PyObject * THPVariable_npu_nms_with_mask(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_nms_with_mask(Tensor input, Scalar iou_threshold)",
  }, /*traceable=*/true);
  torch::ParsedArgs<2> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_nms_with_mask(Tensor input, Scalar iou_threshold) -> (Tensor, Tensor, Tensor)
  
  auto dispatch_npu_nms_with_mask = [](const at::Tensor & input, at::Scalar iou_threshold) -> ::std::tuple<at::Tensor,at::Tensor,at::Tensor> {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_nms_with_mask", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_nms_with_mask(input, iou_threshold);
  };
  return wrap(dispatch_npu_nms_with_mask(_r.tensor(0), _r.scalar(1)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_normalize_batch
static PyObject * THPVariable_npu_normalize_batch(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_normalize_batch(Tensor input, Tensor seq_len, int64_t normalize_type=0)",
  }, /*traceable=*/true);
  torch::ParsedArgs<3> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_normalize_batch(Tensor self, Tensor seq_len, int normalize_type=0) -> Tensor
  
  auto dispatch_npu_normalize_batch = [](const at::Tensor & self, const at::Tensor & seq_len, int64_t normalize_type) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_normalize_batch", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_normalize_batch(self, seq_len, normalize_type);
  };
  return wrap(dispatch_npu_normalize_batch(_r.tensor(0), _r.tensor(1), _r.toInt64(2)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_one_hot
static PyObject * THPVariable_npu_one_hot(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_one_hot(Tensor input, int64_t num_classes=-1, int64_t depth=1, Scalar on_value=1, Scalar off_value=0)",
  }, /*traceable=*/true);
  torch::ParsedArgs<5> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_one_hot(Tensor self, int num_classes=-1, int depth=1, Scalar on_value=1, Scalar off_value=0) -> Tensor
  
  auto dispatch_npu_one_hot = [](const at::Tensor & self, int64_t num_classes, int64_t depth, at::Scalar on_value, at::Scalar off_value) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_one_hot", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_one_hot(self, num_classes, depth, on_value, off_value);
  };
  return wrap(dispatch_npu_one_hot(_r.tensor(0), _r.toInt64(1), _r.toInt64(2), _r.scalar(3), _r.scalar(4)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_pad
static PyObject * THPVariable_npu_pad(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_pad(Tensor input, IntArrayRef paddings)",
  }, /*traceable=*/true);
  torch::ParsedArgs<2> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_pad(Tensor input, int[] paddings) -> Tensor
  
  auto dispatch_npu_pad = [](const at::Tensor & input, at::IntArrayRef paddings) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_pad", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_pad(input, paddings);
  };
  return wrap(dispatch_npu_pad(_r.tensor(0), _r.intlist(1)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_ps_roi_pooling
static PyObject * THPVariable_npu_ps_roi_pooling(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_ps_roi_pooling(Tensor input, Tensor rois, double spatial_scale, int64_t group_size, int64_t output_dim)",
  }, /*traceable=*/true);
  torch::ParsedArgs<5> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_ps_roi_pooling(Tensor self, Tensor rois, float spatial_scale, int group_size, int output_dim) -> Tensor
  
  auto dispatch_npu_ps_roi_pooling = [](const at::Tensor & self, const at::Tensor & rois, double spatial_scale, int64_t group_size, int64_t output_dim) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_ps_roi_pooling", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_ps_roi_pooling(self, rois, spatial_scale, group_size, output_dim);
  };
  return wrap(dispatch_npu_ps_roi_pooling(_r.tensor(0), _r.tensor(1), _r.toDouble(2), _r.toInt64(3), _r.toInt64(4)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_ptiou
static PyObject * THPVariable_npu_ptiou(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_ptiou(Tensor bboxes, Tensor gtboxes, int64_t mode=0)",
  }, /*traceable=*/true);
  torch::ParsedArgs<3> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_ptiou(Tensor bboxes, Tensor gtboxes, int mode=0) -> Tensor
  
  auto dispatch_npu_ptiou = [](const at::Tensor & bboxes, const at::Tensor & gtboxes, int64_t mode) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_ptiou", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_ptiou(bboxes, gtboxes, mode);
  };
  return wrap(dispatch_npu_ptiou(_r.tensor(0), _r.tensor(1), _r.toInt64(2)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_random_choice_with_mask
static PyObject * THPVariable_npu_random_choice_with_mask(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_random_choice_with_mask(Tensor x, int64_t count=256, int64_t seed=0, int64_t seed2=0)",
  }, /*traceable=*/true);
  torch::ParsedArgs<4> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_random_choice_with_mask(Tensor x, int count=256, int seed=0, int seed2=0) -> (Tensor, Tensor)
  
  auto dispatch_npu_random_choice_with_mask = [](const at::Tensor & x, int64_t count, int64_t seed, int64_t seed2) -> ::std::tuple<at::Tensor,at::Tensor> {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_random_choice_with_mask", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_random_choice_with_mask(x, count, seed, seed2);
  };
  return wrap(dispatch_npu_random_choice_with_mask(_r.tensor(0), _r.toInt64(1), _r.toInt64(2), _r.toInt64(3)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_reshape
static PyObject * THPVariable_npu_reshape(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_reshape(Tensor input, IntArrayRef shape, bool can_refresh=False, *, Tensor out=None)",
  }, /*traceable=*/true);
  torch::ParsedArgs<4> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  if (_r.isNone(3)) {
    // aten::npu_reshape(Tensor self, int[] shape, bool can_refresh=False) -> Tensor
    
    auto dispatch_npu_reshape = [](const at::Tensor & self, at::IntArrayRef shape, bool can_refresh) -> at::Tensor {
      //
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_reshape", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_reshape(self, shape, can_refresh);
    };
    return wrap(dispatch_npu_reshape(_r.tensor(0), _r.intlist(1), _r.toBool(2)));
  } else {
    // aten::npu_reshape.out(Tensor self, int[] shape, bool can_refresh=False, *, Tensor(a!) out) -> Tensor(a!)
    
    auto dispatch_npu_reshape_out = [](const at::Tensor & self, at::IntArrayRef shape, bool can_refresh, at::Tensor out) -> at::Tensor {
      //
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_reshape_out", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_reshape_out(self, shape, can_refresh, out);
    };
    return wrap(dispatch_npu_reshape_out(_r.tensor(0), _r.intlist(1), _r.toBool(2), _r.tensor(3)));
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_roi_align
static PyObject * THPVariable_npu_roi_align(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_roi_align(Tensor input, Tensor rois, double spatial_scale, int64_t pooled_height, int64_t pooled_width, int64_t sample_num, int64_t roi_end_mode)",
  }, /*traceable=*/true);
  torch::ParsedArgs<7> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_roi_align(Tensor self, Tensor rois, float spatial_scale, int pooled_height, int pooled_width, int sample_num, int roi_end_mode) -> Tensor
  
  auto dispatch_npu_roi_align = [](const at::Tensor & self, const at::Tensor & rois, double spatial_scale, int64_t pooled_height, int64_t pooled_width, int64_t sample_num, int64_t roi_end_mode) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_roi_align", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_roi_align(self, rois, spatial_scale, pooled_height, pooled_width, sample_num, roi_end_mode);
  };
  return wrap(dispatch_npu_roi_align(_r.tensor(0), _r.tensor(1), _r.toDouble(2), _r.toInt64(3), _r.toInt64(4), _r.toInt64(5), _r.toInt64(6)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_roi_alignbk
static PyObject * THPVariable_npu_roi_alignbk(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_roi_alignbk(Tensor input, Tensor rois, IntArrayRef xdiff_shape, int64_t pooled_width, int64_t pooled_height, double spatial_scale, int64_t sample_num, int64_t? roi_end_mode=None)",
  }, /*traceable=*/true);
  torch::ParsedArgs<8> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_roi_alignbk(Tensor self, Tensor rois, int[] xdiff_shape, int pooled_width, int pooled_height, float spatial_scale, int sample_num, int? roi_end_mode=None) -> Tensor
  
  auto dispatch_npu_roi_alignbk = [](const at::Tensor & self, const at::Tensor & rois, at::IntArrayRef xdiff_shape, int64_t pooled_width, int64_t pooled_height, double spatial_scale, int64_t sample_num, c10::optional<int64_t> roi_end_mode) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_roi_alignbk", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_roi_alignbk(self, rois, xdiff_shape, pooled_width, pooled_height, spatial_scale, sample_num, roi_end_mode);
  };
  return wrap(dispatch_npu_roi_alignbk(_r.tensor(0), _r.tensor(1), _r.intlist(2), _r.toInt64(3), _r.toInt64(4), _r.toDouble(5), _r.toInt64(6), _r.toInt64Optional(7)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_rotated_box_decode
static PyObject * THPVariable_npu_rotated_box_decode(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_rotated_box_decode(Tensor input, Tensor deltas, Tensor weight)",
  }, /*traceable=*/true);
  torch::ParsedArgs<3> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_rotated_box_decode(Tensor self, Tensor deltas, Tensor weight) -> Tensor
  
  auto dispatch_npu_rotated_box_decode = [](const at::Tensor & self, const at::Tensor & deltas, const at::Tensor & weight) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_rotated_box_decode", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_rotated_box_decode(self, deltas, weight);
  };
  return wrap(dispatch_npu_rotated_box_decode(_r.tensor(0), _r.tensor(1), _r.tensor(2)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_rotated_box_encode
static PyObject * THPVariable_npu_rotated_box_encode(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_rotated_box_encode(Tensor input, Tensor gt_bboxes, Tensor weight)",
  }, /*traceable=*/true);
  torch::ParsedArgs<3> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_rotated_box_encode(Tensor self, Tensor gt_bboxes, Tensor weight) -> Tensor
  
  auto dispatch_npu_rotated_box_encode = [](const at::Tensor & self, const at::Tensor & gt_bboxes, const at::Tensor & weight) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_rotated_box_encode", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_rotated_box_encode(self, gt_bboxes, weight);
  };
  return wrap(dispatch_npu_rotated_box_encode(_r.tensor(0), _r.tensor(1), _r.tensor(2)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_rotated_iou
static PyObject * THPVariable_npu_rotated_iou(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_rotated_iou(Tensor input, Tensor query_boxes, bool trans=False, int64_t mode=0, bool is_cross=True, double v_threshold=0.0, double e_threshold=0.0)",
  }, /*traceable=*/true);
  torch::ParsedArgs<7> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_rotated_iou(Tensor self, Tensor query_boxes, bool trans=False, int mode=0, bool is_cross=True, float v_threshold=0.0, float e_threshold=0.0) -> Tensor
  
  auto dispatch_npu_rotated_iou = [](const at::Tensor & self, const at::Tensor & query_boxes, bool trans, int64_t mode, bool is_cross, double v_threshold, double e_threshold) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_rotated_iou", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_rotated_iou(self, query_boxes, trans, mode, is_cross, v_threshold, e_threshold);
  };
  return wrap(dispatch_npu_rotated_iou(_r.tensor(0), _r.tensor(1), _r.toBool(2), _r.toInt64(3), _r.toBool(4), _r.toDouble(5), _r.toDouble(6)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_rotated_overlaps
static PyObject * THPVariable_npu_rotated_overlaps(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_rotated_overlaps(Tensor input, Tensor query_boxes, bool trans=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<3> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_rotated_overlaps(Tensor self, Tensor query_boxes, bool trans=False) -> Tensor
  
  auto dispatch_npu_rotated_overlaps = [](const at::Tensor & self, const at::Tensor & query_boxes, bool trans) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_rotated_overlaps", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_rotated_overlaps(self, query_boxes, trans);
  };
  return wrap(dispatch_npu_rotated_overlaps(_r.tensor(0), _r.tensor(1), _r.toBool(2)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_scaled_masked_softmax
static PyObject * THPVariable_npu_scaled_masked_softmax(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_scaled_masked_softmax(Tensor x, Tensor mask, Scalar scale=1, bool fixed_triu_mask=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<4> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_scaled_masked_softmax(Tensor x, Tensor mask, Scalar scale=1, bool fixed_triu_mask=False) -> Tensor
  
  auto dispatch_npu_scaled_masked_softmax = [](const at::Tensor & x, const at::Tensor & mask, at::Scalar scale, bool fixed_triu_mask) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_scaled_masked_softmax", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_scaled_masked_softmax(x, mask, scale, fixed_triu_mask);
  };
  return wrap(dispatch_npu_scaled_masked_softmax(_r.tensor(0), _r.tensor(1), _r.scalar(2), _r.toBool(3)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_scatter
static PyObject * THPVariable_npu_scatter(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_scatter(Tensor input, Tensor indices, Tensor updates, int64_t dim)",
  }, /*traceable=*/true);
  torch::ParsedArgs<4> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_scatter(Tensor self, Tensor indices, Tensor updates, int dim) -> Tensor
  
  auto dispatch_npu_scatter = [](const at::Tensor & self, const at::Tensor & indices, const at::Tensor & updates, int64_t dim) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_scatter", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_scatter(self, indices, updates, dim);
  };
  return wrap(dispatch_npu_scatter(_r.tensor(0), _r.tensor(1), _r.tensor(2), _r.toInt64(3)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_sign_bits_pack
static PyObject * THPVariable_npu_sign_bits_pack(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_sign_bits_pack(Tensor input, int64_t size)",
  }, /*traceable=*/true);
  torch::ParsedArgs<2> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_sign_bits_pack(Tensor self, int size) -> Tensor
  
  auto dispatch_npu_sign_bits_pack = [](const at::Tensor & self, int64_t size) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_sign_bits_pack", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_sign_bits_pack(self, size);
  };
  return wrap(dispatch_npu_sign_bits_pack(_r.tensor(0), _r.toInt64(1)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_sign_bits_unpack
static PyObject * THPVariable_npu_sign_bits_unpack(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_sign_bits_unpack(Tensor input, int64_t size, ScalarType dtype)",
  }, /*traceable=*/true);
  torch::ParsedArgs<3> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_sign_bits_unpack(Tensor input, int size, ScalarType dtype) -> Tensor
  
  auto dispatch_npu_sign_bits_unpack = [](const at::Tensor & input, int64_t size, at::ScalarType dtype) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_sign_bits_unpack", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_sign_bits_unpack(input, size, dtype);
  };
  return wrap(dispatch_npu_sign_bits_unpack(_r.tensor(0), _r.toInt64(1), _r.scalartype(2)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_silu
static PyObject * THPVariable_npu_silu(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_silu(Tensor input)",
  }, /*traceable=*/true);
  torch::ParsedArgs<1> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_silu(Tensor self) -> Tensor
  
  auto dispatch_npu_silu = [](const at::Tensor & self) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_silu", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_silu(self);
  };
  return wrap(dispatch_npu_silu(_r.tensor(0)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_silu_
static PyObject * THPVariable_npu_silu_(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_silu_(Tensor input)",
  }, /*traceable=*/true);
  torch::ParsedArgs<1> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_silu_(Tensor(a!) self) -> Tensor(a!)
  
  auto dispatch_npu_silu_ = [](at::Tensor self) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_silu_", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_silu_(self);
  };
  return wrap(dispatch_npu_silu_(_r.tensor(0)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_slice
static PyObject * THPVariable_npu_slice(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_slice(Tensor input, IntArrayRef offsets, IntArrayRef size, *, Tensor out=None)",
  }, /*traceable=*/true);
  torch::ParsedArgs<4> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  if (_r.isNone(3)) {
    // aten::npu_slice(Tensor self, int[] offsets, int[] size) -> Tensor
    
    auto dispatch_npu_slice = [](const at::Tensor & self, at::IntArrayRef offsets, at::IntArrayRef size) -> at::Tensor {
      //
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_slice", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_slice(self, offsets, size);
    };
    return wrap(dispatch_npu_slice(_r.tensor(0), _r.intlist(1), _r.intlist(2)));
  } else {
    // aten::npu_slice.out(Tensor self, int[] offsets, int[] size, *, Tensor(a!) out) -> Tensor(a!)
    
    auto dispatch_npu_slice_out = [](const at::Tensor & self, at::IntArrayRef offsets, at::IntArrayRef size, at::Tensor out) -> at::Tensor {
      //
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_slice_out", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_slice_out(self, offsets, size, out);
    };
    return wrap(dispatch_npu_slice_out(_r.tensor(0), _r.intlist(1), _r.intlist(2), _r.tensor(3)));
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_softmax_cross_entropy_with_logits
static PyObject * THPVariable_npu_softmax_cross_entropy_with_logits(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_softmax_cross_entropy_with_logits(Tensor input, Tensor labels)",
  }, /*traceable=*/true);
  torch::ParsedArgs<2> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_softmax_cross_entropy_with_logits(Tensor self, Tensor labels) -> Tensor
  
  auto dispatch_npu_softmax_cross_entropy_with_logits = [](const at::Tensor & self, const at::Tensor & labels) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_softmax_cross_entropy_with_logits", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_softmax_cross_entropy_with_logits(self, labels);
  };
  return wrap(dispatch_npu_softmax_cross_entropy_with_logits(_r.tensor(0), _r.tensor(1)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_sort_v2
static PyObject * THPVariable_npu_sort_v2(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_sort_v2(Tensor input, int64_t dim=-1, bool descending=False, *, Tensor out=None)",
  }, /*traceable=*/true);
  torch::ParsedArgs<4> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  if (_r.isNone(3)) {
    // aten::npu_sort_v2(Tensor self, int dim=-1, bool descending=False) -> Tensor
    
    auto dispatch_npu_sort_v2 = [](const at::Tensor & self, int64_t dim, bool descending) -> at::Tensor {
      //
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_sort_v2", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_sort_v2(self, dim, descending);
    };
    return wrap(dispatch_npu_sort_v2(_r.tensor(0), _r.toInt64(1), _r.toBool(2)));
  } else {
    // aten::npu_sort_v2.out(Tensor self, int dim=-1, bool descending=False, *, Tensor(a!) out) -> Tensor(a!)
    
    auto dispatch_npu_sort_v2_out = [](const at::Tensor & self, int64_t dim, bool descending, at::Tensor out) -> at::Tensor {
      //
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_sort_v2_out", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_sort_v2_out(self, dim, descending, out);
    };
    return wrap(dispatch_npu_sort_v2_out(_r.tensor(0), _r.toInt64(1), _r.toBool(2), _r.tensor(3)));
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_stride_add
static PyObject * THPVariable_npu_stride_add(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_stride_add(Tensor input, Tensor other, Scalar offset1, Scalar offset2, Scalar c1_len)",
  }, /*traceable=*/true);
  torch::ParsedArgs<5> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_stride_add(Tensor self, Tensor other, Scalar offset1, Scalar offset2, Scalar c1_len) -> Tensor
  
  auto dispatch_npu_stride_add = [](const at::Tensor & self, const at::Tensor & other, at::Scalar offset1, at::Scalar offset2, at::Scalar c1_len) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_stride_add", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_stride_add(self, other, offset1, offset2, c1_len);
  };
  return wrap(dispatch_npu_stride_add(_r.tensor(0), _r.tensor(1), _r.scalar(2), _r.scalar(3), _r.scalar(4)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_stride_copy
static PyObject * THPVariable_npu_stride_copy(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_stride_copy(Tensor input, IntArrayRef shape, IntArrayRef stride, Scalar storage_offset, *, Tensor out=None)",
  }, /*traceable=*/true);
  torch::ParsedArgs<5> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  if (_r.isNone(4)) {
    // aten::npu_stride_copy(Tensor self, int[] shape, int[] stride, Scalar storage_offset) -> Tensor
    
    auto dispatch_npu_stride_copy = [](const at::Tensor & self, at::IntArrayRef shape, at::IntArrayRef stride, at::Scalar storage_offset) -> at::Tensor {
      //
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_stride_copy", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_stride_copy(self, shape, stride, storage_offset);
    };
    return wrap(dispatch_npu_stride_copy(_r.tensor(0), _r.intlist(1), _r.intlist(2), _r.scalar(3)));
  } else {
    // aten::npu_stride_copy.out(Tensor self, int[] shape, int[] stride, Scalar storage_offset, *, Tensor(a!) out) -> Tensor(a!)
    
    auto dispatch_npu_stride_copy_out = [](const at::Tensor & self, at::IntArrayRef shape, at::IntArrayRef stride, at::Scalar storage_offset, at::Tensor out) -> at::Tensor {
      //
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_stride_copy_out", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_stride_copy_out(self, shape, stride, storage_offset, out);
    };
    return wrap(dispatch_npu_stride_copy_out(_r.tensor(0), _r.intlist(1), _r.intlist(2), _r.scalar(3), _r.tensor(4)));
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_sub_sample
static PyObject * THPVariable_npu_sub_sample(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_sub_sample(Tensor input, int64_t per_images, double positive_fraction)",
  }, /*traceable=*/true);
  torch::ParsedArgs<3> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_sub_sample(Tensor self, int per_images, float positive_fraction) -> Tensor
  
  auto dispatch_npu_sub_sample = [](const at::Tensor & self, int64_t per_images, double positive_fraction) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_sub_sample", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_sub_sample(self, per_images, positive_fraction);
  };
  return wrap(dispatch_npu_sub_sample(_r.tensor(0), _r.toInt64(1), _r.toDouble(2)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_transpose
static PyObject * THPVariable_npu_transpose(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_transpose(Tensor input, IntArrayRef perm, bool require_contiguous=True, *, Tensor out=None)",
  }, /*traceable=*/true);
  torch::ParsedArgs<4> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  if (_r.isNone(3)) {
    // aten::npu_transpose(Tensor self, int[] perm, bool require_contiguous=True) -> Tensor
    
    auto dispatch_npu_transpose = [](const at::Tensor & self, at::IntArrayRef perm, bool require_contiguous) -> at::Tensor {
      //
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_transpose", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_transpose(self, perm, require_contiguous);
    };
    return wrap(dispatch_npu_transpose(_r.tensor(0), _r.intlist(1), _r.toBool(2)));
  } else {
    // aten::npu_transpose.out(Tensor self, int[] perm, bool require_contiguous=True, *, Tensor(a!) out) -> Tensor(a!)
    
    auto dispatch_npu_transpose_out = [](const at::Tensor & self, at::IntArrayRef perm, bool require_contiguous, at::Tensor out) -> at::Tensor {
      //
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_transpose_out", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_transpose_out(self, perm, require_contiguous, out);
    };
    return wrap(dispatch_npu_transpose_out(_r.tensor(0), _r.intlist(1), _r.toBool(2), _r.tensor(3)));
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_yolo_boxes_encode
static PyObject * THPVariable_npu_yolo_boxes_encode(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_yolo_boxes_encode(Tensor input, Tensor gt_bboxes, Tensor stride, bool performance_mode=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<4> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::npu_yolo_boxes_encode(Tensor self, Tensor gt_bboxes, Tensor stride, bool performance_mode=False) -> Tensor
  
  auto dispatch_npu_yolo_boxes_encode = [](const at::Tensor & self, const at::Tensor & gt_bboxes, const at::Tensor & stride, bool performance_mode) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_yolo_boxes_encode", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_yolo_boxes_encode(self, gt_bboxes, stride, performance_mode);
  };
  return wrap(dispatch_npu_yolo_boxes_encode(_r.tensor(0), _r.tensor(1), _r.tensor(2), _r.toBool(3)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// one_
static PyObject * THPVariable_one_(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "one_(Tensor input)",
  }, /*traceable=*/true);
  torch::ParsedArgs<1> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::one_(Tensor(a!) self) -> Tensor(a!)
  
  auto dispatch_one_ = [](at::Tensor self) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("one_", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::one_(self);
  };
  return wrap(dispatch_one_(_r.tensor(0)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// reverse
static PyObject * THPVariable_reverse(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "reverse(Tensor input, IntArrayRef axis)",
  }, /*traceable=*/true);
  torch::ParsedArgs<2> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::reverse(Tensor self, int[] axis) -> Tensor
  
  auto dispatch_reverse = [](const at::Tensor & self, at::IntArrayRef axis) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("reverse", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::reverse(self, axis);
  };
  return wrap(dispatch_reverse(_r.tensor(0), _r.intlist(1)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

\
// bartlett_window
static PyObject * THPVariable_bartlett_window(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "bartlett_window(int64_t window_length, *, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
    "bartlett_window(int64_t window_length, bool periodic, *, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<7> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  switch (_r.idx) {
    case 0: {
      // aten::bartlett_window(int window_length, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
      const auto options = TensorOptions()
          .dtype(_r.scalartype(1))
          .device(at_npu::key::parse_npu_device(_r.args[3]))
          .layout(_r.layoutOptional(2))
          .requires_grad(_r.toBool(5))
          .pinned_memory(_r.toBool(4));
      torch_npu::utils::maybe_initialize_npu(options);
      
      auto dispatch_bartlett_window = [](int64_t window_length, at::TensorOptions options) -> at::Tensor {
        //
        pybind11::gil_scoped_release no_gil;
        // RECORD_FUNCTION("bartlett_window")
        return torch::bartlett_window(window_length, options);
      };
      return wrap(dispatch_bartlett_window(_r.toInt64(0), options));
    }
    case 1: {
      // aten::bartlett_window.periodic(int window_length, bool periodic, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
      const auto options = TensorOptions()
          .dtype(_r.scalartype(2))
          .device(at_npu::key::parse_npu_device(_r.args[4]))
          .layout(_r.layoutOptional(3))
          .requires_grad(_r.toBool(6))
          .pinned_memory(_r.toBool(5));
      torch_npu::utils::maybe_initialize_npu(options);
      
      auto dispatch_bartlett_window = [](int64_t window_length, bool periodic, at::TensorOptions options) -> at::Tensor {
        //
        pybind11::gil_scoped_release no_gil;
        // RECORD_FUNCTION("bartlett_window")
        return torch::bartlett_window(window_length, periodic, options);
      };
      return wrap(dispatch_bartlett_window(_r.toInt64(0), _r.toBool(1), options));
    }
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
\
// blackman_window
static PyObject * THPVariable_blackman_window(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "blackman_window(int64_t window_length, *, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
    "blackman_window(int64_t window_length, bool periodic, *, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<7> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  switch (_r.idx) {
    case 0: {
      // aten::blackman_window(int window_length, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
      const auto options = TensorOptions()
          .dtype(_r.scalartype(1))
          .device(at_npu::key::parse_npu_device(_r.args[3]))
          .layout(_r.layoutOptional(2))
          .requires_grad(_r.toBool(5))
          .pinned_memory(_r.toBool(4));
      torch_npu::utils::maybe_initialize_npu(options);
      
      auto dispatch_blackman_window = [](int64_t window_length, at::TensorOptions options) -> at::Tensor {
        //
        pybind11::gil_scoped_release no_gil;
        // RECORD_FUNCTION("blackman_window")
        return torch::blackman_window(window_length, options);
      };
      return wrap(dispatch_blackman_window(_r.toInt64(0), options));
    }
    case 1: {
      // aten::blackman_window.periodic(int window_length, bool periodic, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
      const auto options = TensorOptions()
          .dtype(_r.scalartype(2))
          .device(at_npu::key::parse_npu_device(_r.args[4]))
          .layout(_r.layoutOptional(3))
          .requires_grad(_r.toBool(6))
          .pinned_memory(_r.toBool(5));
      torch_npu::utils::maybe_initialize_npu(options);
      
      auto dispatch_blackman_window = [](int64_t window_length, bool periodic, at::TensorOptions options) -> at::Tensor {
        //
        pybind11::gil_scoped_release no_gil;
        // RECORD_FUNCTION("blackman_window")
        return torch::blackman_window(window_length, periodic, options);
      };
      return wrap(dispatch_blackman_window(_r.toInt64(0), _r.toBool(1), options));
    }
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
\
// empty
static PyObject * THPVariable_empty(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "empty(IntArrayRef size, *, DimnameList? names, MemoryFormat? memory_format=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
    "empty(IntArrayRef size, *, MemoryFormat? memory_format=None, Tensor out=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<8> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  switch (_r.idx) {
    case 0: {
      // aten::empty.names(int[] size, *, Dimname[]? names, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, MemoryFormat? memory_format=None) -> Tensor
      auto __names = _r.toDimnameListOptional(1);
      c10::optional<DimnameList> names = __names ? c10::make_optional(DimnameList(__names.value())) : c10::nullopt;
      const auto options = TensorOptions()
          .dtype(_r.scalartype(3))
          .device(at_npu::key::parse_npu_device(_r.args[5]))
          .layout(_r.layoutOptional(4))
          .requires_grad(_r.toBool(7))
          .pinned_memory(_r.toBool(6));
      torch_npu::utils::maybe_initialize_npu(options);
      
      auto dispatch_empty = [](at::IntArrayRef size, c10::optional<at::DimnameList> names, at::TensorOptions options, c10::optional<at::MemoryFormat> memory_format) -> at::Tensor {
        //
        pybind11::gil_scoped_release no_gil;
        // RECORD_FUNCTION("empty")
        return torch::empty(size, names, options, memory_format);
      };
      return wrap(dispatch_empty(_r.intlist(0), names, options, _r.memoryformatOptional(2)));
    }
    case 1: {
      if (_r.isNone(2)) {
        // aten::empty.memory_format(int[] size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, MemoryFormat? memory_format=None) -> Tensor
        const auto options = TensorOptions()
            .dtype(_r.scalartype(3))
            .device(at_npu::key::parse_npu_device(_r.args[5]))
            .layout(_r.layoutOptional(4))
            .requires_grad(_r.toBool(7))
            .pinned_memory(_r.toBool(6));
        torch_npu::utils::maybe_initialize_npu(options);
        
        auto dispatch_empty = [](at::IntArrayRef size, at::TensorOptions options, c10::optional<at::MemoryFormat> memory_format) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("empty")
          return torch::empty(size, options, memory_format);
        };
        return wrap(dispatch_empty(_r.intlist(0), options, _r.memoryformatOptional(1)));
      } else {
        // aten::empty.out(int[] size, *, MemoryFormat? memory_format=None, Tensor(a!) out) -> Tensor(a!)
        check_out_type_matches(_r.tensor(2), _r.scalartype(3),
                               _r.isNone(3), _r.layoutOptional(4),
                               at_npu::key::parse_npu_device(_r.args[5]), _r.isNone(5));
        
        auto dispatch_empty_out = [](at::Tensor out, at::IntArrayRef size, c10::optional<at::MemoryFormat> memory_format) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("empty_out")
          return at::empty_out(out, size, memory_format);
        };
        return wrap(dispatch_empty_out(_r.tensor(2), _r.intlist(0), _r.memoryformatOptional(1)).set_requires_grad(_r.toBool(7)));
      }
    }
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// empty_like
static PyObject * THPVariable_empty_like(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "empty_like(Tensor input, *, MemoryFormat? memory_format=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<7> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::empty_like(Tensor self, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, MemoryFormat? memory_format=None) -> Tensor
  auto self = _r.tensor(0);
  const auto options = TensorOptions()
      .dtype(_r.scalartypeWithDefault(2, self.scalar_type()))
      .device(at_npu::key::parse_npu_device_with_default(_r.args[4], self.device()))
      .layout(_r.layoutWithDefault(3, self.layout()))
      .requires_grad(_r.toBool(6))
      .pinned_memory(_r.toBool(5));
  torch_npu::utils::maybe_initialize_npu(options);
  
  auto dispatch_empty_like = [](const at::Tensor & self, at::TensorOptions options, c10::optional<at::MemoryFormat> memory_format) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    // RECORD_FUNCTION("empty_like")
    return torch::empty_like(self, options, memory_format);
  };
  return wrap(dispatch_empty_like(self, options, _r.memoryformatOptional(1)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// empty_meta
static PyObject * THPVariable_empty_meta(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "empty_meta(IntArrayRef size, *, MemoryFormat? memory_format=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<7> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::empty_meta(int[] size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, MemoryFormat? memory_format=None) -> Tensor
  const auto options = TensorOptions()
      .dtype(_r.scalartype(2))
      .device(at_npu::key::parse_npu_device(_r.args[4]))
      .layout(_r.layoutOptional(3))
      .requires_grad(_r.toBool(6))
      .pinned_memory(_r.toBool(5));
  torch_npu::utils::maybe_initialize_npu(options);
  
  auto dispatch_empty_meta = [](at::IntArrayRef size, at::TensorOptions options, c10::optional<at::MemoryFormat> memory_format) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    // RECORD_FUNCTION("empty_meta")
    return torch::empty_meta(size, options, memory_format);
  };
  return wrap(dispatch_empty_meta(_r.intlist(0), options, _r.memoryformatOptional(1)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// empty_strided
static PyObject * THPVariable_empty_strided(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "empty_strided(IntArrayRef size, IntArrayRef stride, *, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<7> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::empty_strided(int[] size, int[] stride, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
  const auto options = TensorOptions()
      .dtype(_r.scalartype(2))
      .device(at_npu::key::parse_npu_device(_r.args[4]))
      .layout(_r.layoutOptional(3))
      .requires_grad(_r.toBool(6))
      .pinned_memory(_r.toBool(5));
  torch_npu::utils::maybe_initialize_npu(options);
  
  auto dispatch_empty_strided = [](at::IntArrayRef size, at::IntArrayRef stride, at::TensorOptions options) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    // RECORD_FUNCTION("empty_strided")
    return torch::empty_strided(size, stride, options);
  };
  return wrap(dispatch_empty_strided(_r.intlist(0), _r.intlist(1), options));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
\
// eye
static PyObject * THPVariable_eye(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "eye(int64_t n, *, Tensor out=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
    "eye(int64_t n, int64_t m, *, Tensor out=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<8> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  switch (_r.idx) {
    case 0: {
      if (_r.isNone(1)) {
        // aten::eye(int n, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
        const auto options = TensorOptions()
            .dtype(_r.scalartype(2))
            .device(at_npu::key::parse_npu_device(_r.args[4]))
            .layout(_r.layoutOptional(3))
            .requires_grad(_r.toBool(6))
            .pinned_memory(_r.toBool(5));
        torch_npu::utils::maybe_initialize_npu(options);
        
        auto dispatch_eye = [](int64_t n, at::TensorOptions options) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("eye")
          return torch::eye(n, options);
        };
        return wrap(dispatch_eye(_r.toInt64(0), options));
      } else {
        // aten::eye.out(int n, *, Tensor(a!) out) -> Tensor(a!)
        check_out_type_matches(_r.tensor(1), _r.scalartype(2),
                               _r.isNone(2), _r.layoutOptional(3),
                               at_npu::key::parse_npu_device(_r.args[4]), _r.isNone(4));
        
        auto dispatch_eye_out = [](at::Tensor out, int64_t n) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("eye_out")
          return at::eye_out(out, n);
        };
        return wrap(dispatch_eye_out(_r.tensor(1), _r.toInt64(0)).set_requires_grad(_r.toBool(6)));
      }
    }
    case 1: {
      if (_r.isNone(2)) {
        // aten::eye.m(int n, int m, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
        const auto options = TensorOptions()
            .dtype(_r.scalartype(3))
            .device(at_npu::key::parse_npu_device(_r.args[5]))
            .layout(_r.layoutOptional(4))
            .requires_grad(_r.toBool(7))
            .pinned_memory(_r.toBool(6));
        torch_npu::utils::maybe_initialize_npu(options);
        
        auto dispatch_eye = [](int64_t n, int64_t m, at::TensorOptions options) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("eye")
          return torch::eye(n, m, options);
        };
        return wrap(dispatch_eye(_r.toInt64(0), _r.toInt64(1), options));
      } else {
        // aten::eye.m_out(int n, int m, *, Tensor(a!) out) -> Tensor(a!)
        check_out_type_matches(_r.tensor(2), _r.scalartype(3),
                               _r.isNone(3), _r.layoutOptional(4),
                               at_npu::key::parse_npu_device(_r.args[5]), _r.isNone(5));
        
        auto dispatch_eye_out = [](at::Tensor out, int64_t n, int64_t m) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("eye_out")
          return at::eye_out(out, n, m);
        };
        return wrap(dispatch_eye_out(_r.tensor(2), _r.toInt64(0), _r.toInt64(1)).set_requires_grad(_r.toBool(7)));
      }
    }
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// from_file
static PyObject * THPVariable_from_file(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "from_file(std::string filename, bool? shared=None, int64_t? size=0, *, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<8> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::from_file(str filename, bool? shared=None, int? size=0, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
  const auto options = TensorOptions()
      .dtype(_r.scalartype(3))
      .device(at_npu::key::parse_npu_device(_r.args[5]))
      .layout(_r.layoutOptional(4))
      .requires_grad(_r.toBool(7))
      .pinned_memory(_r.toBool(6));
  torch_npu::utils::maybe_initialize_npu(options);
  
  auto dispatch_from_file = [](std::string filename, c10::optional<bool> shared, c10::optional<int64_t> size, at::TensorOptions options) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    // RECORD_FUNCTION("from_file")
    return torch::from_file(filename, shared, size, options);
  };
  return wrap(dispatch_from_file(_r.string(0), _r.toBoolOptional(1), _r.toInt64Optional(2), options));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// full_like
static PyObject * THPVariable_full_like(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "full_like(Tensor input, Scalar fill_value, *, MemoryFormat? memory_format=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<8> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::full_like(Tensor self, Scalar fill_value, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, MemoryFormat? memory_format=None) -> Tensor
  auto self = _r.tensor(0);
  const auto options = TensorOptions()
      .dtype(_r.scalartypeWithDefault(3, self.scalar_type()))
      .device(at_npu::key::parse_npu_device_with_default(_r.args[5], self.device()))
      .layout(_r.layoutWithDefault(4, self.layout()))
      .requires_grad(_r.toBool(7))
      .pinned_memory(_r.toBool(6));
  torch_npu::utils::maybe_initialize_npu(options);
  
  auto dispatch_full_like = [](const at::Tensor & self, at::Scalar fill_value, at::TensorOptions options, c10::optional<at::MemoryFormat> memory_format) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    // RECORD_FUNCTION("full_like")
    return torch::full_like(self, fill_value, options, memory_format);
  };
  return wrap(dispatch_full_like(self, _r.scalar(1), options, _r.memoryformatOptional(2)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
\
// hamming_window
static PyObject * THPVariable_hamming_window(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "hamming_window(int64_t window_length, *, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
    "hamming_window(int64_t window_length, bool periodic, *, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
    "hamming_window(int64_t window_length, bool periodic, double alpha, *, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
    "hamming_window(int64_t window_length, bool periodic, double alpha, double beta, *, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<9> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  switch (_r.idx) {
    case 0: {
      // aten::hamming_window(int window_length, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
      const auto options = TensorOptions()
          .dtype(_r.scalartype(1))
          .device(at_npu::key::parse_npu_device(_r.args[3]))
          .layout(_r.layoutOptional(2))
          .requires_grad(_r.toBool(5))
          .pinned_memory(_r.toBool(4));
      torch_npu::utils::maybe_initialize_npu(options);
      
      auto dispatch_hamming_window = [](int64_t window_length, at::TensorOptions options) -> at::Tensor {
        //
        pybind11::gil_scoped_release no_gil;
        // RECORD_FUNCTION("hamming_window")
        return torch::hamming_window(window_length, options);
      };
      return wrap(dispatch_hamming_window(_r.toInt64(0), options));
    }
    case 1: {
      // aten::hamming_window.periodic(int window_length, bool periodic, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
      const auto options = TensorOptions()
          .dtype(_r.scalartype(2))
          .device(at_npu::key::parse_npu_device(_r.args[4]))
          .layout(_r.layoutOptional(3))
          .requires_grad(_r.toBool(6))
          .pinned_memory(_r.toBool(5));
      torch_npu::utils::maybe_initialize_npu(options);
      
      auto dispatch_hamming_window = [](int64_t window_length, bool periodic, at::TensorOptions options) -> at::Tensor {
        //
        pybind11::gil_scoped_release no_gil;
        // RECORD_FUNCTION("hamming_window")
        return torch::hamming_window(window_length, periodic, options);
      };
      return wrap(dispatch_hamming_window(_r.toInt64(0), _r.toBool(1), options));
    }
    case 2: {
      // aten::hamming_window.periodic_alpha(int window_length, bool periodic, float alpha, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
      const auto options = TensorOptions()
          .dtype(_r.scalartype(3))
          .device(at_npu::key::parse_npu_device(_r.args[5]))
          .layout(_r.layoutOptional(4))
          .requires_grad(_r.toBool(7))
          .pinned_memory(_r.toBool(6));
      torch_npu::utils::maybe_initialize_npu(options);
      
      auto dispatch_hamming_window = [](int64_t window_length, bool periodic, double alpha, at::TensorOptions options) -> at::Tensor {
        //
        pybind11::gil_scoped_release no_gil;
        // RECORD_FUNCTION("hamming_window")
        return torch::hamming_window(window_length, periodic, alpha, options);
      };
      return wrap(dispatch_hamming_window(_r.toInt64(0), _r.toBool(1), _r.toDouble(2), options));
    }
    case 3: {
      // aten::hamming_window.periodic_alpha_beta(int window_length, bool periodic, float alpha, float beta, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
      const auto options = TensorOptions()
          .dtype(_r.scalartype(4))
          .device(at_npu::key::parse_npu_device(_r.args[6]))
          .layout(_r.layoutOptional(5))
          .requires_grad(_r.toBool(8))
          .pinned_memory(_r.toBool(7));
      torch_npu::utils::maybe_initialize_npu(options);
      
      auto dispatch_hamming_window = [](int64_t window_length, bool periodic, double alpha, double beta, at::TensorOptions options) -> at::Tensor {
        //
        pybind11::gil_scoped_release no_gil;
        // RECORD_FUNCTION("hamming_window")
        return torch::hamming_window(window_length, periodic, alpha, beta, options);
      };
      return wrap(dispatch_hamming_window(_r.toInt64(0), _r.toBool(1), _r.toDouble(2), _r.toDouble(3), options));
    }
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
\
// hann_window
static PyObject * THPVariable_hann_window(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "hann_window(int64_t window_length, *, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
    "hann_window(int64_t window_length, bool periodic, *, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<7> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  switch (_r.idx) {
    case 0: {
      // aten::hann_window(int window_length, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
      const auto options = TensorOptions()
          .dtype(_r.scalartype(1))
          .device(at_npu::key::parse_npu_device(_r.args[3]))
          .layout(_r.layoutOptional(2))
          .requires_grad(_r.toBool(5))
          .pinned_memory(_r.toBool(4));
      torch_npu::utils::maybe_initialize_npu(options);
      
      auto dispatch_hann_window = [](int64_t window_length, at::TensorOptions options) -> at::Tensor {
        //
        pybind11::gil_scoped_release no_gil;
        // RECORD_FUNCTION("hann_window")
        return torch::hann_window(window_length, options);
      };
      return wrap(dispatch_hann_window(_r.toInt64(0), options));
    }
    case 1: {
      // aten::hann_window.periodic(int window_length, bool periodic, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
      const auto options = TensorOptions()
          .dtype(_r.scalartype(2))
          .device(at_npu::key::parse_npu_device(_r.args[4]))
          .layout(_r.layoutOptional(3))
          .requires_grad(_r.toBool(6))
          .pinned_memory(_r.toBool(5));
      torch_npu::utils::maybe_initialize_npu(options);
      
      auto dispatch_hann_window = [](int64_t window_length, bool periodic, at::TensorOptions options) -> at::Tensor {
        //
        pybind11::gil_scoped_release no_gil;
        // RECORD_FUNCTION("hann_window")
        return torch::hann_window(window_length, periodic, options);
      };
      return wrap(dispatch_hann_window(_r.toInt64(0), _r.toBool(1), options));
    }
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
\
// kaiser_window
static PyObject * THPVariable_kaiser_window(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "kaiser_window(int64_t window_length, *, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
    "kaiser_window(int64_t window_length, bool periodic, *, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
    "kaiser_window(int64_t window_length, bool periodic, double beta, *, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<8> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  switch (_r.idx) {
    case 0: {
      // aten::kaiser_window(int window_length, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
      const auto options = TensorOptions()
          .dtype(_r.scalartype(1))
          .device(at_npu::key::parse_npu_device(_r.args[3]))
          .layout(_r.layoutOptional(2))
          .requires_grad(_r.toBool(5))
          .pinned_memory(_r.toBool(4));
      torch_npu::utils::maybe_initialize_npu(options);
      
      auto dispatch_kaiser_window = [](int64_t window_length, at::TensorOptions options) -> at::Tensor {
        //
        pybind11::gil_scoped_release no_gil;
        // RECORD_FUNCTION("kaiser_window")
        return torch::kaiser_window(window_length, options);
      };
      return wrap(dispatch_kaiser_window(_r.toInt64(0), options));
    }
    case 1: {
      // aten::kaiser_window.periodic(int window_length, bool periodic, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
      const auto options = TensorOptions()
          .dtype(_r.scalartype(2))
          .device(at_npu::key::parse_npu_device(_r.args[4]))
          .layout(_r.layoutOptional(3))
          .requires_grad(_r.toBool(6))
          .pinned_memory(_r.toBool(5));
      torch_npu::utils::maybe_initialize_npu(options);
      
      auto dispatch_kaiser_window = [](int64_t window_length, bool periodic, at::TensorOptions options) -> at::Tensor {
        //
        pybind11::gil_scoped_release no_gil;
        // RECORD_FUNCTION("kaiser_window")
        return torch::kaiser_window(window_length, periodic, options);
      };
      return wrap(dispatch_kaiser_window(_r.toInt64(0), _r.toBool(1), options));
    }
    case 2: {
      // aten::kaiser_window.beta(int window_length, bool periodic, float beta, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
      const auto options = TensorOptions()
          .dtype(_r.scalartype(3))
          .device(at_npu::key::parse_npu_device(_r.args[5]))
          .layout(_r.layoutOptional(4))
          .requires_grad(_r.toBool(7))
          .pinned_memory(_r.toBool(6));
      torch_npu::utils::maybe_initialize_npu(options);
      
      auto dispatch_kaiser_window = [](int64_t window_length, bool periodic, double beta, at::TensorOptions options) -> at::Tensor {
        //
        pybind11::gil_scoped_release no_gil;
        // RECORD_FUNCTION("kaiser_window")
        return torch::kaiser_window(window_length, periodic, beta, options);
      };
      return wrap(dispatch_kaiser_window(_r.toInt64(0), _r.toBool(1), _r.toDouble(2), options));
    }
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// linspace
static PyObject * THPVariable_linspace(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "linspace(Scalar start, Scalar end, int64_t? steps=None, *, Tensor out=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<9> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  if (_r.isNone(3)) {
    // aten::linspace(Scalar start, Scalar end, int? steps=None, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
    const auto options = TensorOptions()
        .dtype(_r.scalartype(4))
        .device(at_npu::key::parse_npu_device(_r.args[6]))
        .layout(_r.layoutOptional(5))
        .requires_grad(_r.toBool(8))
        .pinned_memory(_r.toBool(7));
    torch_npu::utils::maybe_initialize_npu(options);
    
    auto dispatch_linspace = [](at::Scalar start, at::Scalar end, c10::optional<int64_t> steps, at::TensorOptions options) -> at::Tensor {
      //
      pybind11::gil_scoped_release no_gil;
      // RECORD_FUNCTION("linspace")
      return torch::linspace(start, end, steps, options);
    };
    return wrap(dispatch_linspace(_r.scalar(0), _r.scalar(1), _r.toInt64Optional(2), options));
  } else {
    // aten::linspace.out(Scalar start, Scalar end, int? steps=None, *, Tensor(a!) out) -> Tensor(a!)
    check_out_type_matches(_r.tensor(3), _r.scalartype(4),
                           _r.isNone(4), _r.layoutOptional(5),
                           at_npu::key::parse_npu_device(_r.args[6]), _r.isNone(6));
    
    auto dispatch_linspace_out = [](at::Tensor out, at::Scalar start, at::Scalar end, c10::optional<int64_t> steps) -> at::Tensor {
      //
      pybind11::gil_scoped_release no_gil;
      // RECORD_FUNCTION("linspace_out")
      return at::linspace_out(out, start, end, steps);
    };
    return wrap(dispatch_linspace_out(_r.tensor(3), _r.scalar(0), _r.scalar(1), _r.toInt64Optional(2)).set_requires_grad(_r.toBool(8)));
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// logspace
static PyObject * THPVariable_logspace(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "logspace(Scalar start, Scalar end, int64_t? steps=None, double base=10.0, *, Tensor out=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<10> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  if (_r.isNone(4)) {
    // aten::logspace(Scalar start, Scalar end, int? steps=None, float base=10.0, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
    const auto options = TensorOptions()
        .dtype(_r.scalartype(5))
        .device(at_npu::key::parse_npu_device(_r.args[7]))
        .layout(_r.layoutOptional(6))
        .requires_grad(_r.toBool(9))
        .pinned_memory(_r.toBool(8));
    torch_npu::utils::maybe_initialize_npu(options);
    
    auto dispatch_logspace = [](at::Scalar start, at::Scalar end, c10::optional<int64_t> steps, double base, at::TensorOptions options) -> at::Tensor {
      //
      pybind11::gil_scoped_release no_gil;
      // RECORD_FUNCTION("logspace")
      return torch::logspace(start, end, steps, base, options);
    };
    return wrap(dispatch_logspace(_r.scalar(0), _r.scalar(1), _r.toInt64Optional(2), _r.toDouble(3), options));
  } else {
    // aten::logspace.out(Scalar start, Scalar end, int? steps=None, float base=10.0, *, Tensor(a!) out) -> Tensor(a!)
    check_out_type_matches(_r.tensor(4), _r.scalartype(5),
                           _r.isNone(5), _r.layoutOptional(6),
                           at_npu::key::parse_npu_device(_r.args[7]), _r.isNone(7));
    
    auto dispatch_logspace_out = [](at::Tensor out, at::Scalar start, at::Scalar end, c10::optional<int64_t> steps, double base) -> at::Tensor {
      //
      pybind11::gil_scoped_release no_gil;
      // RECORD_FUNCTION("logspace_out")
      return at::logspace_out(out, start, end, steps, base);
    };
    return wrap(dispatch_logspace_out(_r.tensor(4), _r.scalar(0), _r.scalar(1), _r.toInt64Optional(2), _r.toDouble(3)).set_requires_grad(_r.toBool(9)));
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
\
// normal
static PyObject * THPVariable_normal(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "normal(Tensor mean, Tensor std, *, Generator? generator=None, Tensor out=None)",
    "normal(Tensor mean, double std=1, *, Generator? generator=None, Tensor out=None)",
    "normal(double mean, Tensor std, *, Generator? generator=None, Tensor out=None)",
    "normal(double mean, double std, IntArrayRef size, *, Generator? generator=None, Tensor out=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<10> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  switch (_r.idx) {
    case 0: {
      if (_r.isNone(3)) {
        // aten::normal.Tensor_Tensor(Tensor mean, Tensor std, *, Generator? generator=None) -> Tensor
        
        auto dispatch_normal = [](const at::Tensor & mean, const at::Tensor & std, c10::optional<at::Generator> generator) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("normal")
          return at::normal(mean, std, generator);
        };
        return wrap(dispatch_normal(_r.tensor(0), _r.tensor(1), _r.generator(2)));
      } else {
        // aten::normal.Tensor_Tensor_out(Tensor mean, Tensor std, *, Generator? generator=None, Tensor(a!) out) -> Tensor(a!)
        
        auto dispatch_normal_out = [](at::Tensor out, const at::Tensor & mean, const at::Tensor & std, c10::optional<at::Generator> generator) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("normal_out")
          return at::normal_out(out, mean, std, generator);
        };
        return wrap(dispatch_normal_out(_r.tensor(3), _r.tensor(0), _r.tensor(1), _r.generator(2)));
      }
    }
    case 1: {
      if (_r.isNone(3)) {
        // aten::normal.Tensor_float(Tensor mean, float std=1, *, Generator? generator=None) -> Tensor
        
        auto dispatch_normal = [](const at::Tensor & mean, double std, c10::optional<at::Generator> generator) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("normal")
          return at::normal(mean, std, generator);
        };
        return wrap(dispatch_normal(_r.tensor(0), _r.toDouble(1), _r.generator(2)));
      } else {
        // aten::normal.Tensor_float_out(Tensor mean, float std=1, *, Generator? generator=None, Tensor(a!) out) -> Tensor(a!)
        
        auto dispatch_normal_out = [](at::Tensor out, const at::Tensor & mean, double std, c10::optional<at::Generator> generator) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("normal_out")
          return at::normal_out(out, mean, std, generator);
        };
        return wrap(dispatch_normal_out(_r.tensor(3), _r.tensor(0), _r.toDouble(1), _r.generator(2)));
      }
    }
    case 2: {
      if (_r.isNone(3)) {
        // aten::normal.float_Tensor(float mean, Tensor std, *, Generator? generator=None) -> Tensor
        
        auto dispatch_normal = [](double mean, const at::Tensor & std, c10::optional<at::Generator> generator) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("normal")
          return at::normal(mean, std, generator);
        };
        return wrap(dispatch_normal(_r.toDouble(0), _r.tensor(1), _r.generator(2)));
      } else {
        // aten::normal.float_Tensor_out(float mean, Tensor std, *, Generator? generator=None, Tensor(a!) out) -> Tensor(a!)
        
        auto dispatch_normal_out = [](at::Tensor out, double mean, const at::Tensor & std, c10::optional<at::Generator> generator) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("normal_out")
          return at::normal_out(out, mean, std, generator);
        };
        return wrap(dispatch_normal_out(_r.tensor(3), _r.toDouble(0), _r.tensor(1), _r.generator(2)));
      }
    }
    case 3: {
      if (_r.isNone(4)) {
        // aten::normal.float_float(float mean, float std, int[] size, *, Generator? generator=None, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
        const auto options = TensorOptions()
            .dtype(_r.scalartype(5))
            .device(at_npu::key::parse_npu_device(_r.args[7]))
            .layout(_r.layoutOptional(6))
            .requires_grad(_r.toBool(9))
            .pinned_memory(_r.toBool(8));
        torch_npu::utils::maybe_initialize_npu(options);
        
        auto dispatch_normal = [](double mean, double std, at::IntArrayRef size, c10::optional<at::Generator> generator, at::TensorOptions options) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("normal")
          return torch::normal(mean, std, size, generator, options);
        };
        return wrap(dispatch_normal(_r.toDouble(0), _r.toDouble(1), _r.intlist(2), _r.generator(3), options));
      } else {
        // aten::normal.float_float_out(float mean, float std, int[] size, *, Generator? generator=None, Tensor(a!) out) -> Tensor(a!)
        check_out_type_matches(_r.tensor(4), _r.scalartype(5),
                               _r.isNone(5), _r.layoutOptional(6),
                               at_npu::key::parse_npu_device(_r.args[7]), _r.isNone(7));
        
        auto dispatch_normal_out = [](at::Tensor out, double mean, double std, at::IntArrayRef size, c10::optional<at::Generator> generator) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("normal_out")
          return at::normal_out(out, mean, std, size, generator);
        };
        return wrap(dispatch_normal_out(_r.tensor(4), _r.toDouble(0), _r.toDouble(1), _r.intlist(2), _r.generator(3)).set_requires_grad(_r.toBool(9)));
      }
    }
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
\
// ones
static PyObject * THPVariable_ones(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "ones(IntArrayRef size, *, DimnameList? names, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
    "ones(IntArrayRef size, *, Tensor out=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<7> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  switch (_r.idx) {
    case 0: {
      // aten::ones.names(int[] size, *, Dimname[]? names, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
      auto __names = _r.toDimnameListOptional(1);
      c10::optional<DimnameList> names = __names ? c10::make_optional(DimnameList(__names.value())) : c10::nullopt;
      const auto options = TensorOptions()
          .dtype(_r.scalartype(2))
          .device(at_npu::key::parse_npu_device(_r.args[4]))
          .layout(_r.layoutOptional(3))
          .requires_grad(_r.toBool(6))
          .pinned_memory(_r.toBool(5));
      torch_npu::utils::maybe_initialize_npu(options);
      
      auto dispatch_ones = [](at::IntArrayRef size, c10::optional<at::DimnameList> names, at::TensorOptions options) -> at::Tensor {
        //
        pybind11::gil_scoped_release no_gil;
        // RECORD_FUNCTION("ones")
        return torch::ones(size, names, options);
      };
      return wrap(dispatch_ones(_r.intlist(0), names, options));
    }
    case 1: {
      if (_r.isNone(1)) {
        // aten::ones(int[] size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
        const auto options = TensorOptions()
            .dtype(_r.scalartype(2))
            .device(at_npu::key::parse_npu_device(_r.args[4]))
            .layout(_r.layoutOptional(3))
            .requires_grad(_r.toBool(6))
            .pinned_memory(_r.toBool(5));
        torch_npu::utils::maybe_initialize_npu(options);
        
        auto dispatch_ones = [](at::IntArrayRef size, at::TensorOptions options) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("ones")
          return torch::ones(size, options);
        };
        return wrap(dispatch_ones(_r.intlist(0), options));
      } else {
        // aten::ones.out(int[] size, *, Tensor(a!) out) -> Tensor(a!)
        check_out_type_matches(_r.tensor(1), _r.scalartype(2),
                               _r.isNone(2), _r.layoutOptional(3),
                               at_npu::key::parse_npu_device(_r.args[4]), _r.isNone(4));
        
        auto dispatch_ones_out = [](at::Tensor out, at::IntArrayRef size) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("ones_out")
          return at::ones_out(out, size);
        };
        return wrap(dispatch_ones_out(_r.tensor(1), _r.intlist(0)).set_requires_grad(_r.toBool(6)));
      }
    }
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// ones_like
static PyObject * THPVariable_ones_like(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "ones_like(Tensor input, *, MemoryFormat? memory_format=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<7> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::ones_like(Tensor self, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, MemoryFormat? memory_format=None) -> Tensor
  auto self = _r.tensor(0);
  const auto options = TensorOptions()
      .dtype(_r.scalartypeWithDefault(2, self.scalar_type()))
      .device(at_npu::key::parse_npu_device_with_default(_r.args[4], self.device()))
      .layout(_r.layoutWithDefault(3, self.layout()))
      .requires_grad(_r.toBool(6))
      .pinned_memory(_r.toBool(5));
  torch_npu::utils::maybe_initialize_npu(options);
  
  auto dispatch_ones_like = [](const at::Tensor & self, at::TensorOptions options, c10::optional<at::MemoryFormat> memory_format) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    // RECORD_FUNCTION("ones_like")
    return torch::ones_like(self, options, memory_format);
  };
  return wrap(dispatch_ones_like(self, options, _r.memoryformatOptional(1)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
\
// rand
static PyObject * THPVariable_rand(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "rand(IntArrayRef size, *, Generator? generator, DimnameList? names, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
    "rand(IntArrayRef size, *, Generator? generator, Tensor out=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
    "rand(IntArrayRef size, *, Tensor out=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
    "rand(IntArrayRef size, *, DimnameList? names, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<8> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  switch (_r.idx) {
    case 0: {
      // aten::rand.generator_with_names(int[] size, *, Generator? generator, Dimname[]? names, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
      auto __names = _r.toDimnameListOptional(2);
      c10::optional<DimnameList> names = __names ? c10::make_optional(DimnameList(__names.value())) : c10::nullopt;
      const auto options = TensorOptions()
          .dtype(_r.scalartype(3))
          .device(at_npu::key::parse_npu_device(_r.args[5]))
          .layout(_r.layoutOptional(4))
          .requires_grad(_r.toBool(7))
          .pinned_memory(_r.toBool(6));
      torch_npu::utils::maybe_initialize_npu(options);
      
      auto dispatch_rand = [](at::IntArrayRef size, c10::optional<at::Generator> generator, c10::optional<at::DimnameList> names, at::TensorOptions options) -> at::Tensor {
        //
        pybind11::gil_scoped_release no_gil;
        // RECORD_FUNCTION("rand")
        return torch::rand(size, generator, names, options);
      };
      return wrap(dispatch_rand(_r.intlist(0), _r.generator(1), names, options));
    }
    case 1: {
      if (_r.isNone(2)) {
        // aten::rand.generator(int[] size, *, Generator? generator, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
        const auto options = TensorOptions()
            .dtype(_r.scalartype(3))
            .device(at_npu::key::parse_npu_device(_r.args[5]))
            .layout(_r.layoutOptional(4))
            .requires_grad(_r.toBool(7))
            .pinned_memory(_r.toBool(6));
        torch_npu::utils::maybe_initialize_npu(options);
        
        auto dispatch_rand = [](at::IntArrayRef size, c10::optional<at::Generator> generator, at::TensorOptions options) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("rand")
          return torch::rand(size, generator, options);
        };
        return wrap(dispatch_rand(_r.intlist(0), _r.generator(1), options));
      } else {
        // aten::rand.generator_out(int[] size, *, Generator? generator, Tensor(a!) out) -> Tensor(a!)
        check_out_type_matches(_r.tensor(2), _r.scalartype(3),
                               _r.isNone(3), _r.layoutOptional(4),
                               at_npu::key::parse_npu_device(_r.args[5]), _r.isNone(5));
        
        auto dispatch_rand_out = [](at::Tensor out, at::IntArrayRef size, c10::optional<at::Generator> generator) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("rand_out")
          return at::rand_out(out, size, generator);
        };
        return wrap(dispatch_rand_out(_r.tensor(2), _r.intlist(0), _r.generator(1)).set_requires_grad(_r.toBool(7)));
      }
    }
    case 2: {
      if (_r.isNone(1)) {
        // aten::rand(int[] size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
        const auto options = TensorOptions()
            .dtype(_r.scalartype(2))
            .device(at_npu::key::parse_npu_device(_r.args[4]))
            .layout(_r.layoutOptional(3))
            .requires_grad(_r.toBool(6))
            .pinned_memory(_r.toBool(5));
        torch_npu::utils::maybe_initialize_npu(options);
        
        auto dispatch_rand = [](at::IntArrayRef size, at::TensorOptions options) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("rand")
          return torch::rand(size, options);
        };
        return wrap(dispatch_rand(_r.intlist(0), options));
      } else {
        // aten::rand.out(int[] size, *, Tensor(a!) out) -> Tensor(a!)
        check_out_type_matches(_r.tensor(1), _r.scalartype(2),
                               _r.isNone(2), _r.layoutOptional(3),
                               at_npu::key::parse_npu_device(_r.args[4]), _r.isNone(4));
        
        auto dispatch_rand_out = [](at::Tensor out, at::IntArrayRef size) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("rand_out")
          return at::rand_out(out, size);
        };
        return wrap(dispatch_rand_out(_r.tensor(1), _r.intlist(0)).set_requires_grad(_r.toBool(6)));
      }
    }
    case 3: {
      // aten::rand.names(int[] size, *, Dimname[]? names, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
      auto __names = _r.toDimnameListOptional(1);
      c10::optional<DimnameList> names = __names ? c10::make_optional(DimnameList(__names.value())) : c10::nullopt;
      const auto options = TensorOptions()
          .dtype(_r.scalartype(2))
          .device(at_npu::key::parse_npu_device(_r.args[4]))
          .layout(_r.layoutOptional(3))
          .requires_grad(_r.toBool(6))
          .pinned_memory(_r.toBool(5));
      torch_npu::utils::maybe_initialize_npu(options);
      
      auto dispatch_rand = [](at::IntArrayRef size, c10::optional<at::DimnameList> names, at::TensorOptions options) -> at::Tensor {
        //
        pybind11::gil_scoped_release no_gil;
        // RECORD_FUNCTION("rand")
        return torch::rand(size, names, options);
      };
      return wrap(dispatch_rand(_r.intlist(0), names, options));
    }
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// rand_like
static PyObject * THPVariable_rand_like(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "rand_like(Tensor input, *, MemoryFormat? memory_format=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<7> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::rand_like(Tensor self, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, MemoryFormat? memory_format=None) -> Tensor
  auto self = _r.tensor(0);
  const auto options = TensorOptions()
      .dtype(_r.scalartypeWithDefault(2, self.scalar_type()))
      .device(at_npu::key::parse_npu_device_with_default(_r.args[4], self.device()))
      .layout(_r.layoutWithDefault(3, self.layout()))
      .requires_grad(_r.toBool(6))
      .pinned_memory(_r.toBool(5));
  torch_npu::utils::maybe_initialize_npu(options);
  
  auto dispatch_rand_like = [](const at::Tensor & self, at::TensorOptions options, c10::optional<at::MemoryFormat> memory_format) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    // RECORD_FUNCTION("rand_like")
    return torch::rand_like(self, options, memory_format);
  };
  return wrap(dispatch_rand_like(self, options, _r.memoryformatOptional(1)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
\
// randint_like
static PyObject * THPVariable_randint_like(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "randint_like(Tensor input, int64_t high, *, MemoryFormat? memory_format=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
    "randint_like(Tensor input, int64_t low, int64_t high, *, MemoryFormat? memory_format=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<9> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  switch (_r.idx) {
    case 0: {
      // aten::randint_like(Tensor self, int high, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, MemoryFormat? memory_format=None) -> Tensor
      auto self = _r.tensor(0);
      const auto options = TensorOptions()
          .dtype(_r.scalartypeWithDefault(3, self.scalar_type()))
          .device(at_npu::key::parse_npu_device_with_default(_r.args[5], self.device()))
          .layout(_r.layoutWithDefault(4, self.layout()))
          .requires_grad(_r.toBool(7))
          .pinned_memory(_r.toBool(6));
      torch_npu::utils::maybe_initialize_npu(options);
      
      auto dispatch_randint_like = [](const at::Tensor & self, int64_t high, at::TensorOptions options, c10::optional<at::MemoryFormat> memory_format) -> at::Tensor {
        //
        pybind11::gil_scoped_release no_gil;
        // RECORD_FUNCTION("randint_like")
        return torch::randint_like(self, high, options, memory_format);
      };
      return wrap(dispatch_randint_like(self, _r.toInt64(1), options, _r.memoryformatOptional(2)));
    }
    case 1: {
      // aten::randint_like.low_dtype(Tensor self, int low, int high, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, MemoryFormat? memory_format=None) -> Tensor
      auto self = _r.tensor(0);
      const auto options = TensorOptions()
          .dtype(_r.scalartypeWithDefault(4, self.scalar_type()))
          .device(at_npu::key::parse_npu_device_with_default(_r.args[6], self.device()))
          .layout(_r.layoutWithDefault(5, self.layout()))
          .requires_grad(_r.toBool(8))
          .pinned_memory(_r.toBool(7));
      torch_npu::utils::maybe_initialize_npu(options);
      
      auto dispatch_randint_like = [](const at::Tensor & self, int64_t low, int64_t high, at::TensorOptions options, c10::optional<at::MemoryFormat> memory_format) -> at::Tensor {
        //
        pybind11::gil_scoped_release no_gil;
        // RECORD_FUNCTION("randint_like")
        return torch::randint_like(self, low, high, options, memory_format);
      };
      return wrap(dispatch_randint_like(self, _r.toInt64(1), _r.toInt64(2), options, _r.memoryformatOptional(3)));
    }
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
\
// randn
static PyObject * THPVariable_randn(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "randn(IntArrayRef size, *, Generator? generator, DimnameList? names, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
    "randn(IntArrayRef size, *, Generator? generator, Tensor out=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
    "randn(IntArrayRef size, *, Tensor out=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
    "randn(IntArrayRef size, *, DimnameList? names, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<8> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  switch (_r.idx) {
    case 0: {
      // aten::randn.generator_with_names(int[] size, *, Generator? generator, Dimname[]? names, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
      auto __names = _r.toDimnameListOptional(2);
      c10::optional<DimnameList> names = __names ? c10::make_optional(DimnameList(__names.value())) : c10::nullopt;
      const auto options = TensorOptions()
          .dtype(_r.scalartype(3))
          .device(at_npu::key::parse_npu_device(_r.args[5]))
          .layout(_r.layoutOptional(4))
          .requires_grad(_r.toBool(7))
          .pinned_memory(_r.toBool(6));
      torch_npu::utils::maybe_initialize_npu(options);
      
      auto dispatch_randn = [](at::IntArrayRef size, c10::optional<at::Generator> generator, c10::optional<at::DimnameList> names, at::TensorOptions options) -> at::Tensor {
        //
        pybind11::gil_scoped_release no_gil;
        // RECORD_FUNCTION("randn")
        return torch::randn(size, generator, names, options);
      };
      return wrap(dispatch_randn(_r.intlist(0), _r.generator(1), names, options));
    }
    case 1: {
      if (_r.isNone(2)) {
        // aten::randn.generator(int[] size, *, Generator? generator, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
        const auto options = TensorOptions()
            .dtype(_r.scalartype(3))
            .device(at_npu::key::parse_npu_device(_r.args[5]))
            .layout(_r.layoutOptional(4))
            .requires_grad(_r.toBool(7))
            .pinned_memory(_r.toBool(6));
        torch_npu::utils::maybe_initialize_npu(options);
        
        auto dispatch_randn = [](at::IntArrayRef size, c10::optional<at::Generator> generator, at::TensorOptions options) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("randn")
          return torch::randn(size, generator, options);
        };
        return wrap(dispatch_randn(_r.intlist(0), _r.generator(1), options));
      } else {
        // aten::randn.generator_out(int[] size, *, Generator? generator, Tensor(a!) out) -> Tensor(a!)
        check_out_type_matches(_r.tensor(2), _r.scalartype(3),
                               _r.isNone(3), _r.layoutOptional(4),
                               at_npu::key::parse_npu_device(_r.args[5]), _r.isNone(5));
        
        auto dispatch_randn_out = [](at::Tensor out, at::IntArrayRef size, c10::optional<at::Generator> generator) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("randn_out")
          return at::randn_out(out, size, generator);
        };
        return wrap(dispatch_randn_out(_r.tensor(2), _r.intlist(0), _r.generator(1)).set_requires_grad(_r.toBool(7)));
      }
    }
    case 2: {
      if (_r.isNone(1)) {
        // aten::randn(int[] size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
        const auto options = TensorOptions()
            .dtype(_r.scalartype(2))
            .device(at_npu::key::parse_npu_device(_r.args[4]))
            .layout(_r.layoutOptional(3))
            .requires_grad(_r.toBool(6))
            .pinned_memory(_r.toBool(5));
        torch_npu::utils::maybe_initialize_npu(options);
        
        auto dispatch_randn = [](at::IntArrayRef size, at::TensorOptions options) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("randn")
          return torch::randn(size, options);
        };
        return wrap(dispatch_randn(_r.intlist(0), options));
      } else {
        // aten::randn.out(int[] size, *, Tensor(a!) out) -> Tensor(a!)
        check_out_type_matches(_r.tensor(1), _r.scalartype(2),
                               _r.isNone(2), _r.layoutOptional(3),
                               at_npu::key::parse_npu_device(_r.args[4]), _r.isNone(4));
        
        auto dispatch_randn_out = [](at::Tensor out, at::IntArrayRef size) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("randn_out")
          return at::randn_out(out, size);
        };
        return wrap(dispatch_randn_out(_r.tensor(1), _r.intlist(0)).set_requires_grad(_r.toBool(6)));
      }
    }
    case 3: {
      // aten::randn.names(int[] size, *, Dimname[]? names, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
      auto __names = _r.toDimnameListOptional(1);
      c10::optional<DimnameList> names = __names ? c10::make_optional(DimnameList(__names.value())) : c10::nullopt;
      const auto options = TensorOptions()
          .dtype(_r.scalartype(2))
          .device(at_npu::key::parse_npu_device(_r.args[4]))
          .layout(_r.layoutOptional(3))
          .requires_grad(_r.toBool(6))
          .pinned_memory(_r.toBool(5));
      torch_npu::utils::maybe_initialize_npu(options);
      
      auto dispatch_randn = [](at::IntArrayRef size, c10::optional<at::DimnameList> names, at::TensorOptions options) -> at::Tensor {
        //
        pybind11::gil_scoped_release no_gil;
        // RECORD_FUNCTION("randn")
        return torch::randn(size, names, options);
      };
      return wrap(dispatch_randn(_r.intlist(0), names, options));
    }
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// randn_like
static PyObject * THPVariable_randn_like(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "randn_like(Tensor input, *, MemoryFormat? memory_format=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<7> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::randn_like(Tensor self, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, MemoryFormat? memory_format=None) -> Tensor
  auto self = _r.tensor(0);
  const auto options = TensorOptions()
      .dtype(_r.scalartypeWithDefault(2, self.scalar_type()))
      .device(at_npu::key::parse_npu_device_with_default(_r.args[4], self.device()))
      .layout(_r.layoutWithDefault(3, self.layout()))
      .requires_grad(_r.toBool(6))
      .pinned_memory(_r.toBool(5));
  torch_npu::utils::maybe_initialize_npu(options);
  
  auto dispatch_randn_like = [](const at::Tensor & self, at::TensorOptions options, c10::optional<at::MemoryFormat> memory_format) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    // RECORD_FUNCTION("randn_like")
    return torch::randn_like(self, options, memory_format);
  };
  return wrap(dispatch_randn_like(self, options, _r.memoryformatOptional(1)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
\
// randperm
static PyObject * THPVariable_randperm(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "randperm(int64_t n, *, Generator? generator, Tensor out=None, ScalarType dtype=torch.int64, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
    "randperm(int64_t n, *, Tensor out=None, ScalarType dtype=torch.int64, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<8> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  switch (_r.idx) {
    case 0: {
      if (_r.isNone(2)) {
        // aten::randperm.generator(int n, *, Generator? generator, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
        const auto options = TensorOptions()
            .dtype(_r.scalartype(3))
            .device(at_npu::key::parse_npu_device(_r.args[5]))
            .layout(_r.layoutOptional(4))
            .requires_grad(_r.toBool(7))
            .pinned_memory(_r.toBool(6));
        torch_npu::utils::maybe_initialize_npu(options);
        
        auto dispatch_randperm = [](int64_t n, c10::optional<at::Generator> generator, at::TensorOptions options) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("randperm")
          return torch::randperm(n, generator, options);
        };
        return wrap(dispatch_randperm(_r.toInt64(0), _r.generator(1), options));
      } else {
        // aten::randperm.generator_out(int n, *, Generator? generator, Tensor(a!) out) -> Tensor(a!)
        check_out_type_matches(_r.tensor(2), _r.scalartype(3),
                               _r.isNone(3), _r.layoutOptional(4),
                               at_npu::key::parse_npu_device(_r.args[5]), _r.isNone(5));
        
        auto dispatch_randperm_out = [](at::Tensor out, int64_t n, c10::optional<at::Generator> generator) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("randperm_out")
          return at::randperm_out(out, n, generator);
        };
        return wrap(dispatch_randperm_out(_r.tensor(2), _r.toInt64(0), _r.generator(1)).set_requires_grad(_r.toBool(7)));
      }
    }
    case 1: {
      if (_r.isNone(1)) {
        // aten::randperm(int n, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
        const auto options = TensorOptions()
            .dtype(_r.scalartype(2))
            .device(at_npu::key::parse_npu_device(_r.args[4]))
            .layout(_r.layoutOptional(3))
            .requires_grad(_r.toBool(6))
            .pinned_memory(_r.toBool(5));
        torch_npu::utils::maybe_initialize_npu(options);
        
        auto dispatch_randperm = [](int64_t n, at::TensorOptions options) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("randperm")
          return torch::randperm(n, options);
        };
        return wrap(dispatch_randperm(_r.toInt64(0), options));
      } else {
        // aten::randperm.out(int n, *, Tensor(a!) out) -> Tensor(a!)
        check_out_type_matches(_r.tensor(1), _r.scalartype(2),
                               _r.isNone(2), _r.layoutOptional(3),
                               at_npu::key::parse_npu_device(_r.args[4]), _r.isNone(4));
        
        auto dispatch_randperm_out = [](at::Tensor out, int64_t n) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("randperm_out")
          return at::randperm_out(out, n);
        };
        return wrap(dispatch_randperm_out(_r.tensor(1), _r.toInt64(0)).set_requires_grad(_r.toBool(6)));
      }
    }
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// scalar_tensor
static PyObject * THPVariable_scalar_tensor(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "scalar_tensor(Scalar s, *, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<6> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::scalar_tensor(Scalar s, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
  const auto options = TensorOptions()
      .dtype(_r.scalartype(1))
      .device(at_npu::key::parse_npu_device(_r.args[3]))
      .layout(_r.layoutOptional(2))
      .requires_grad(_r.toBool(5))
      .pinned_memory(_r.toBool(4));
  torch_npu::utils::maybe_initialize_npu(options);
  
  auto dispatch_scalar_tensor = [](at::Scalar s, at::TensorOptions options) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    // RECORD_FUNCTION("scalar_tensor")
    return torch::scalar_tensor(s, options);
  };
  return wrap(dispatch_scalar_tensor(_r.scalar(0), options));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// tril_indices
static PyObject * THPVariable_tril_indices(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "tril_indices(int64_t row, int64_t col, int64_t offset=0, *, ScalarType dtype=torch.int64, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<8> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::tril_indices(int row, int col, int offset=0, *, ScalarType? dtype=long, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
  const auto options = TensorOptions()
      .dtype(_r.scalartype(3))
      .device(at_npu::key::parse_npu_device(_r.args[5]))
      .layout(_r.layoutOptional(4))
      .requires_grad(_r.toBool(7))
      .pinned_memory(_r.toBool(6));
  torch_npu::utils::maybe_initialize_npu(options);
  
  auto dispatch_tril_indices = [](int64_t row, int64_t col, int64_t offset, at::TensorOptions options) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    // RECORD_FUNCTION("tril_indices")
    return torch::tril_indices(row, col, offset, options);
  };
  return wrap(dispatch_tril_indices(_r.toInt64(0), _r.toInt64(1), _r.toInt64(2), options));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// triu_indices
static PyObject * THPVariable_triu_indices(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "triu_indices(int64_t row, int64_t col, int64_t offset=0, *, ScalarType dtype=torch.int64, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<8> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::triu_indices(int row, int col, int offset=0, *, ScalarType? dtype=long, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
  const auto options = TensorOptions()
      .dtype(_r.scalartype(3))
      .device(at_npu::key::parse_npu_device(_r.args[5]))
      .layout(_r.layoutOptional(4))
      .requires_grad(_r.toBool(7))
      .pinned_memory(_r.toBool(6));
  torch_npu::utils::maybe_initialize_npu(options);
  
  auto dispatch_triu_indices = [](int64_t row, int64_t col, int64_t offset, at::TensorOptions options) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    // RECORD_FUNCTION("triu_indices")
    return torch::triu_indices(row, col, offset, options);
  };
  return wrap(dispatch_triu_indices(_r.toInt64(0), _r.toInt64(1), _r.toInt64(2), options));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
\
// zeros
static PyObject * THPVariable_zeros(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "zeros(IntArrayRef size, *, DimnameList? names, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
    "zeros(IntArrayRef size, *, Tensor out=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<7> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  switch (_r.idx) {
    case 0: {
      // aten::zeros.names(int[] size, *, Dimname[]? names, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
      auto __names = _r.toDimnameListOptional(1);
      c10::optional<DimnameList> names = __names ? c10::make_optional(DimnameList(__names.value())) : c10::nullopt;
      const auto options = TensorOptions()
          .dtype(_r.scalartype(2))
          .device(at_npu::key::parse_npu_device(_r.args[4]))
          .layout(_r.layoutOptional(3))
          .requires_grad(_r.toBool(6))
          .pinned_memory(_r.toBool(5));
      torch_npu::utils::maybe_initialize_npu(options);
      
      auto dispatch_zeros = [](at::IntArrayRef size, c10::optional<at::DimnameList> names, at::TensorOptions options) -> at::Tensor {
        //
        pybind11::gil_scoped_release no_gil;
        // RECORD_FUNCTION("zeros")
        return torch::zeros(size, names, options);
      };
      return wrap(dispatch_zeros(_r.intlist(0), names, options));
    }
    case 1: {
      if (_r.isNone(1)) {
        // aten::zeros(int[] size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
        const auto options = TensorOptions()
            .dtype(_r.scalartype(2))
            .device(at_npu::key::parse_npu_device(_r.args[4]))
            .layout(_r.layoutOptional(3))
            .requires_grad(_r.toBool(6))
            .pinned_memory(_r.toBool(5));
        torch_npu::utils::maybe_initialize_npu(options);
        
        auto dispatch_zeros = [](at::IntArrayRef size, at::TensorOptions options) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("zeros")
          return torch::zeros(size, options);
        };
        return wrap(dispatch_zeros(_r.intlist(0), options));
      } else {
        // aten::zeros.out(int[] size, *, Tensor(a!) out) -> Tensor(a!)
        check_out_type_matches(_r.tensor(1), _r.scalartype(2),
                               _r.isNone(2), _r.layoutOptional(3),
                               at_npu::key::parse_npu_device(_r.args[4]), _r.isNone(4));
        
        auto dispatch_zeros_out = [](at::Tensor out, at::IntArrayRef size) -> at::Tensor {
          //
          pybind11::gil_scoped_release no_gil;
          // RECORD_FUNCTION("zeros_out")
          return at::zeros_out(out, size);
        };
        return wrap(dispatch_zeros_out(_r.tensor(1), _r.intlist(0)).set_requires_grad(_r.toBool(6)));
      }
    }
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// zeros_like
static PyObject * THPVariable_zeros_like(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "zeros_like(Tensor input, *, MemoryFormat? memory_format=None, ScalarType dtype=None, Layout layout=torch.strided, Device device=None, bool pin_memory=False, bool requires_grad=False)",
  }, /*traceable=*/true);
  torch::ParsedArgs<7> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if(_r.has_torch_function()) {
    return torch::handle_torch_function(_r, args, kwargs, THPVariableFunctionsModule, "torch");
  }
  // aten::zeros_like(Tensor self, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, MemoryFormat? memory_format=None) -> Tensor
  auto self = _r.tensor(0);
  const auto options = TensorOptions()
      .dtype(_r.scalartypeWithDefault(2, self.scalar_type()))
      .device(at_npu::key::parse_npu_device_with_default(_r.args[4], self.device()))
      .layout(_r.layoutWithDefault(3, self.layout()))
      .requires_grad(_r.toBool(6))
      .pinned_memory(_r.toBool(5));
  torch_npu::utils::maybe_initialize_npu(options);
  
  auto dispatch_zeros_like = [](const at::Tensor & self, at::TensorOptions options, c10::optional<at::MemoryFormat> memory_format) -> at::Tensor {
    //
    pybind11::gil_scoped_release no_gil;
    // RECORD_FUNCTION("zeros_like")
    return torch::zeros_like(self, options, memory_format);
  };
  return wrap(dispatch_zeros_like(self, options, _r.memoryformatOptional(1)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

}} // namespace torch_npu::autograd
