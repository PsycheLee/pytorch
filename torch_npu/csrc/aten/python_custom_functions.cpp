// @generated from /mnt/e/File/PyTorch/pytorch-1.8/zj_pytorch/pytorch/scripts/../scripts/codegen/templates/python_custom_functions.cpp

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

static PyObject * THPVariable__dropout_with_byte_mask(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable__npu_dropout(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_copy_memory_(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_dropout_with_byte_mask(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_empty_with_format(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_fast_gelu(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_get_npu_format(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_alloc_float_status(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_anchor_response_flags(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_apply_adam(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_batch_nms(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_bert_apply_adam(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_bmmV2(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_bounding_box_decode(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_bounding_box_encode(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_broadcast(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_clear_float_status(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_confusion_transpose(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_conv2d(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_conv3d(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_conv_transpose2d(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_convolution(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_convolution_transpose(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_deformable_conv2d(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_deformable_conv2dbk(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_dropout_do_mask(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_dropout_gen_mask(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_dropout_with_add_softmax(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_dtype_cast(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_format_cast(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_format_cast_(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_get_float_status(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_giou(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_grid_assign_positive(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_gru(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_ifmr(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_indexing(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_iou(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_layer_norm_eval(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_linear(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_lstm(PyObject* self_, PyObject* args, PyObject* kwargs);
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
static PyObject * THPVariable_npu_scatter(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_silu(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_silu_(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_slice(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_softmax_cross_entropy_with_logits(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_sort_v2(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_stride_add(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_stride_copy(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_sub_sample(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_transpose(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_transpose_to_contiguous(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_npu_yolo_boxes_encode(PyObject* self_, PyObject* args, PyObject* kwargs);
static PyObject * THPVariable_one_(PyObject* self_, PyObject* args, PyObject* kwargs);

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

// XXX: ops that are bound here are not exposed to the C++ api nor the JIT.
// Any new ops added here should be accompanied with a comment why they are not
// being registered through native_functions.yaml, and be tagged cpp / JIT
static PyMethodDef torch_functions[] = {
  {"_dropout_with_byte_mask", castPyCFunctionWithKeywords(THPVariable__dropout_with_byte_mask), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"_npu_dropout", castPyCFunctionWithKeywords(THPVariable__npu_dropout), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"copy_memory_", castPyCFunctionWithKeywords(THPVariable_copy_memory_), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"dropout_with_byte_mask", castPyCFunctionWithKeywords(THPVariable_dropout_with_byte_mask), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"empty_with_format", castPyCFunctionWithKeywords(THPVariable_empty_with_format), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"fast_gelu", castPyCFunctionWithKeywords(THPVariable_fast_gelu), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"get_npu_format", castPyCFunctionWithKeywords(THPVariable_get_npu_format), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_alloc_float_status", castPyCFunctionWithKeywords(THPVariable_npu_alloc_float_status), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_anchor_response_flags", castPyCFunctionWithKeywords(THPVariable_npu_anchor_response_flags), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_apply_adam", castPyCFunctionWithKeywords(THPVariable_npu_apply_adam), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_batch_nms", castPyCFunctionWithKeywords(THPVariable_npu_batch_nms), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_bert_apply_adam", castPyCFunctionWithKeywords(THPVariable_npu_bert_apply_adam), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_bmmV2", castPyCFunctionWithKeywords(THPVariable_npu_bmmV2), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_bounding_box_decode", castPyCFunctionWithKeywords(THPVariable_npu_bounding_box_decode), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_bounding_box_encode", castPyCFunctionWithKeywords(THPVariable_npu_bounding_box_encode), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_broadcast", castPyCFunctionWithKeywords(THPVariable_npu_broadcast), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_clear_float_status", castPyCFunctionWithKeywords(THPVariable_npu_clear_float_status), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_confusion_transpose", castPyCFunctionWithKeywords(THPVariable_npu_confusion_transpose), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_conv2d", castPyCFunctionWithKeywords(THPVariable_npu_conv2d), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_conv3d", castPyCFunctionWithKeywords(THPVariable_npu_conv3d), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_conv_transpose2d", castPyCFunctionWithKeywords(THPVariable_npu_conv_transpose2d), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_convolution", castPyCFunctionWithKeywords(THPVariable_npu_convolution), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_convolution_transpose", castPyCFunctionWithKeywords(THPVariable_npu_convolution_transpose), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_deformable_conv2d", castPyCFunctionWithKeywords(THPVariable_npu_deformable_conv2d), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_deformable_conv2dbk", castPyCFunctionWithKeywords(THPVariable_npu_deformable_conv2dbk), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_dropout_do_mask", castPyCFunctionWithKeywords(THPVariable_npu_dropout_do_mask), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_dropout_gen_mask", castPyCFunctionWithKeywords(THPVariable_npu_dropout_gen_mask), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_dropout_with_add_softmax", castPyCFunctionWithKeywords(THPVariable_npu_dropout_with_add_softmax), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_dtype_cast", castPyCFunctionWithKeywords(THPVariable_npu_dtype_cast), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_format_cast", castPyCFunctionWithKeywords(THPVariable_npu_format_cast), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_format_cast_", castPyCFunctionWithKeywords(THPVariable_npu_format_cast_), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_get_float_status", castPyCFunctionWithKeywords(THPVariable_npu_get_float_status), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_giou", castPyCFunctionWithKeywords(THPVariable_npu_giou), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_grid_assign_positive", castPyCFunctionWithKeywords(THPVariable_npu_grid_assign_positive), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_gru", castPyCFunctionWithKeywords(THPVariable_npu_gru), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_ifmr", castPyCFunctionWithKeywords(THPVariable_npu_ifmr), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_indexing", castPyCFunctionWithKeywords(THPVariable_npu_indexing), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_iou", castPyCFunctionWithKeywords(THPVariable_npu_iou), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_layer_norm_eval", castPyCFunctionWithKeywords(THPVariable_npu_layer_norm_eval), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_linear", castPyCFunctionWithKeywords(THPVariable_npu_linear), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_lstm", castPyCFunctionWithKeywords(THPVariable_npu_lstm), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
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
  {"npu_scatter", castPyCFunctionWithKeywords(THPVariable_npu_scatter), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_silu", castPyCFunctionWithKeywords(THPVariable_npu_silu), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_silu_", castPyCFunctionWithKeywords(THPVariable_npu_silu_), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_slice", castPyCFunctionWithKeywords(THPVariable_npu_slice), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_softmax_cross_entropy_with_logits", castPyCFunctionWithKeywords(THPVariable_npu_softmax_cross_entropy_with_logits), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_sort_v2", castPyCFunctionWithKeywords(THPVariable_npu_sort_v2), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_stride_add", castPyCFunctionWithKeywords(THPVariable_npu_stride_add), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_stride_copy", castPyCFunctionWithKeywords(THPVariable_npu_stride_copy), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_sub_sample", castPyCFunctionWithKeywords(THPVariable_npu_sub_sample), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_transpose", castPyCFunctionWithKeywords(THPVariable_npu_transpose), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_transpose_to_contiguous", castPyCFunctionWithKeywords(THPVariable_npu_transpose_to_contiguous), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"npu_yolo_boxes_encode", castPyCFunctionWithKeywords(THPVariable_npu_yolo_boxes_encode), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
  {"one_", castPyCFunctionWithKeywords(THPVariable_one_), METH_VARARGS | METH_KEYWORDS | METH_STATIC, NULL},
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

// _dropout_with_byte_mask
static PyObject * THPVariable__dropout_with_byte_mask(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "_dropout_with_byte_mask(Tensor input, double p)",
  }, /*traceable=*/true);
  torch::ParsedArgs<2> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  // aten::_dropout_with_byte_mask(Tensor self, float p) -> (Tensor, Tensor)
  
  auto dispatch__dropout_with_byte_mask = [](const at::Tensor & self, double p) -> ::std::tuple<at::Tensor,at::Tensor> {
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
  // aten::_npu_dropout(Tensor self, float p) -> (Tensor, Tensor)
  
  auto dispatch__npu_dropout = [](const at::Tensor & self, double p) -> ::std::tuple<at::Tensor,at::Tensor> {
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("_npu_dropout", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::_npu_dropout(self, p);
  };
  return wrap(dispatch__npu_dropout(_r.tensor(0), _r.toDouble(1)));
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
  // aten::copy_memory_(Tensor(a!) self, Tensor src, bool non_blocking=False) -> Tensor(a!)
  
  auto dispatch_copy_memory_ = [](at::Tensor self, const at::Tensor & src, bool non_blocking) -> at::Tensor {
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("copy_memory_", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::copy_memory_(self, src, non_blocking);
  };
  return wrap(dispatch_copy_memory_(_r.tensor(0), _r.tensor(1), _r.toBool(2)));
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
  // aten::dropout_with_byte_mask(Tensor self, float p, bool train) -> Tensor
  
  auto dispatch_dropout_with_byte_mask = [](const at::Tensor & self, double p, bool train) -> at::Tensor {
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
  switch (_r.idx) {
    case 0: {
      // aten::empty_with_format(int[] size, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, int acl_format=2) -> Tensor
      
      auto dispatch_empty_with_format = [](at::IntArrayRef size, c10::optional<at::ScalarType> dtype, c10::optional<at::Layout> layout, c10::optional<at::Device> device, c10::optional<bool> pin_memory, int64_t acl_format) -> at::Tensor {
        pybind11::gil_scoped_release no_gil;
        RECORD_FUNCTION("empty_with_format", std::vector<c10::IValue>({}));
        return at_npu::native::NPUNativeFunctions::empty_with_format(size, dtype, layout, device, pin_memory, acl_format);
      };
      return wrap(dispatch_empty_with_format(_r.intlist(0), _r.scalartype(2), _r.layoutOptional(3), _r.device(4), _r.toBool(5), _r.toInt64(1)));
    }
    case 1: {
      // aten::empty_with_format.names(int[] size, Dimname[]? names, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None, int acl_format=2) -> Tensor
      auto __names = _r.toDimnameListOptional(1);
      c10::optional<DimnameList> names = __names ? c10::make_optional(DimnameList(__names.value())) : c10::nullopt;
      auto dispatch_empty_with_format = [](at::IntArrayRef size, c10::optional<at::DimnameList> names, c10::optional<at::ScalarType> dtype, c10::optional<at::Layout> layout, c10::optional<at::Device> device, c10::optional<bool> pin_memory, int64_t acl_format) -> at::Tensor {
        pybind11::gil_scoped_release no_gil;
        RECORD_FUNCTION("empty_with_format", std::vector<c10::IValue>({}));
        return at_npu::native::NPUNativeFunctions::empty_with_format(size, names, dtype, layout, device, pin_memory, acl_format);
      };
      return wrap(dispatch_empty_with_format(_r.intlist(0), names, _r.scalartype(3), _r.layoutOptional(4), _r.device(5), _r.toBool(6), _r.toInt64(2)));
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
  // aten::fast_gelu(Tensor self) -> Tensor
  
  auto dispatch_fast_gelu = [](const at::Tensor & self) -> at::Tensor {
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
  // aten::get_npu_format(Tensor self) -> int
  
  auto dispatch_get_npu_format = [](const at::Tensor & self) -> int64_t {
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("get_npu_format", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::get_npu_format(self);
  };
  return wrap(dispatch_get_npu_format(_r.tensor(0)));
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
  // aten::npu_alloc_float_status(Tensor self) -> Tensor
  
  auto dispatch_npu_alloc_float_status = [](const at::Tensor & self) -> at::Tensor {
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
  // aten::npu_anchor_response_flags(Tensor self, int[2] featmap_size, int[2] stride, int num_base_anchors) -> Tensor
  
  auto dispatch_npu_anchor_response_flags = [](const at::Tensor & self, at::IntArrayRef featmap_size, at::IntArrayRef stride, int64_t num_base_anchors) -> at::Tensor {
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
  if (_r.isNone(9)) {
    // aten::npu_apply_adam(Scalar beta1_power, Scalar beta2_power, Scalar lr, Scalar beta1, Scalar beta2, Scalar epsilon, Tensor grad, bool? use_locking, bool? use_nesterov) -> (Tensor, Tensor, Tensor)
    
    auto dispatch_npu_apply_adam = [](at::Scalar beta1_power, at::Scalar beta2_power, at::Scalar lr, at::Scalar beta1, at::Scalar beta2, at::Scalar epsilon, const at::Tensor & grad, c10::optional<bool> use_locking, c10::optional<bool> use_nesterov) -> ::std::tuple<at::Tensor,at::Tensor,at::Tensor> {
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_apply_adam", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_apply_adam(beta1_power, beta2_power, lr, beta1, beta2, epsilon, grad, use_locking, use_nesterov);
    };
    return wrap(dispatch_npu_apply_adam(_r.scalar(0), _r.scalar(1), _r.scalar(2), _r.scalar(3), _r.scalar(4), _r.scalar(5), _r.tensor(6), _r.toBoolOptional(7), _r.toBoolOptional(8)));
  } else {
    // aten::npu_apply_adam.out(Scalar beta1_power, Scalar beta2_power, Scalar lr, Scalar beta1, Scalar beta2, Scalar epsilon, Tensor grad, bool? use_locking, bool? use_nesterov, *, Tensor(a!) var, Tensor(b!) m, Tensor(c!) v) -> (Tensor(a!), Tensor(b!), Tensor(c!))
    auto out = _r.tensorlist_n<3>(9);
    auto dispatch_npu_apply_adam_out = [](at::Scalar beta1_power, at::Scalar beta2_power, at::Scalar lr, at::Scalar beta1, at::Scalar beta2, at::Scalar epsilon, const at::Tensor & grad, c10::optional<bool> use_locking, c10::optional<bool> use_nesterov, at::Tensor & var, at::Tensor & m, at::Tensor & v) -> ::std::tuple<at::Tensor,at::Tensor,at::Tensor> {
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
  // aten::npu_batch_nms(Tensor self, Tensor scores, float score_threshold, float iou_threshold, int max_size_per_class, int max_total_size, bool change_coordinate_frame=False, bool transpose_box=False) -> (Tensor, Tensor, Tensor, Tensor)
  
  auto dispatch_npu_batch_nms = [](const at::Tensor & self, const at::Tensor & scores, double score_threshold, double iou_threshold, int64_t max_size_per_class, int64_t max_total_size, bool change_coordinate_frame, bool transpose_box) -> ::std::tuple<at::Tensor,at::Tensor,at::Tensor,at::Tensor> {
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
  if (_r.isNone(10)) {
    // aten::npu_bert_apply_adam(Scalar lr, Scalar beta1, Scalar beta2, Scalar epsilon, Tensor grad, Scalar max_grad_norm, Scalar global_grad_norm, Scalar weight_decay, Scalar? step_size=None, int adam_mode=0) -> (Tensor var, Tensor m, Tensor v)
    
    auto dispatch_npu_bert_apply_adam = [](at::Scalar lr, at::Scalar beta1, at::Scalar beta2, at::Scalar epsilon, const at::Tensor & grad, at::Scalar max_grad_norm, at::Scalar global_grad_norm, at::Scalar weight_decay, c10::optional<at::Scalar> step_size, int64_t adam_mode) -> ::std::tuple<at::Tensor,at::Tensor,at::Tensor> {
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_bert_apply_adam", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_bert_apply_adam(lr, beta1, beta2, epsilon, grad, max_grad_norm, global_grad_norm, weight_decay, step_size, adam_mode);
    };
    return wrap(&NamedTuple, dispatch_npu_bert_apply_adam(_r.scalar(0), _r.scalar(1), _r.scalar(2), _r.scalar(3), _r.tensor(4), _r.scalar(5), _r.scalar(6), _r.scalar(7), _r.scalarOptional(8), _r.toInt64(9)));
  } else {
    // aten::npu_bert_apply_adam.out(Scalar lr, Scalar beta1, Scalar beta2, Scalar epsilon, Tensor grad, Scalar max_grad_norm, Scalar global_grad_norm, Scalar weight_decay, Scalar? step_size=None, int adam_mode=0, *, Tensor(a!) var, Tensor(b!) m, Tensor(c!) v) -> (Tensor(a!), Tensor(b!), Tensor(c!))
    auto out = _r.tensorlist_n<3>(10);
    auto dispatch_npu_bert_apply_adam_out = [](at::Scalar lr, at::Scalar beta1, at::Scalar beta2, at::Scalar epsilon, const at::Tensor & grad, at::Scalar max_grad_norm, at::Scalar global_grad_norm, at::Scalar weight_decay, c10::optional<at::Scalar> step_size, int64_t adam_mode, at::Tensor & var, at::Tensor & m, at::Tensor & v) -> ::std::tuple<at::Tensor,at::Tensor,at::Tensor> {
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
  // aten::npu_bmmV2(Tensor self, Tensor mat2, int[] output_sizes) -> Tensor
  
  auto dispatch_npu_bmmV2 = [](const at::Tensor & self, const at::Tensor & mat2, at::IntArrayRef output_sizes) -> at::Tensor {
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
  // aten::npu_bounding_box_decode(Tensor rois, Tensor deltas, float means0, float means1, float means2, float means3, float stds0, float stds1, float stds2, float stds3, int[1] max_shape, float wh_ratio_clip) -> Tensor
  
  auto dispatch_npu_bounding_box_decode = [](const at::Tensor & rois, const at::Tensor & deltas, double means0, double means1, double means2, double means3, double stds0, double stds1, double stds2, double stds3, at::IntArrayRef max_shape, double wh_ratio_clip) -> at::Tensor {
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
  // aten::npu_bounding_box_encode(Tensor anchor_box, Tensor ground_truth_box, float means0, float means1, float means2, float means3, float stds0, float stds1, float stds2, float stds3) -> Tensor
  
  auto dispatch_npu_bounding_box_encode = [](const at::Tensor & anchor_box, const at::Tensor & ground_truth_box, double means0, double means1, double means2, double means3, double stds0, double stds1, double stds2, double stds3) -> at::Tensor {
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
  if (_r.isNone(2)) {
    // aten::npu_broadcast(Tensor self, int[] size) -> Tensor
    
    auto dispatch_npu_broadcast = [](const at::Tensor & self, at::IntArrayRef size) -> at::Tensor {
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_broadcast", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_broadcast(self, size);
    };
    return wrap(dispatch_npu_broadcast(_r.tensor(0), _r.intlist(1)));
  } else {
    // aten::npu_broadcast.out(Tensor self, int[] size, *, Tensor(a!) out) -> Tensor(a!)
    
    auto dispatch_npu_broadcast_out = [](const at::Tensor & self, at::IntArrayRef size, at::Tensor out) -> at::Tensor {
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_broadcast_out", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_broadcast_out(self, size, out);
    };
    return wrap(dispatch_npu_broadcast_out(_r.tensor(0), _r.intlist(1), _r.tensor(2)));
  }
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
  // aten::npu_clear_float_status(Tensor self) -> Tensor
  
  auto dispatch_npu_clear_float_status = [](const at::Tensor & self) -> at::Tensor {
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
  // aten::npu_confusion_transpose(Tensor self, int[] perm, int[] shape, bool transpose_first) -> Tensor
  
  auto dispatch_npu_confusion_transpose = [](const at::Tensor & self, at::IntArrayRef perm, at::IntArrayRef shape, bool transpose_first) -> at::Tensor {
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
  if (_r.isNone(7)) {
    // aten::npu_conv2d(Tensor input, Tensor weight, Tensor? bias, int[] stride, int[] padding, int[] dilation, int groups) -> Tensor
    
    auto dispatch_npu_conv2d = [](const at::Tensor & input, const at::Tensor & weight, const c10::optional<at::Tensor> & bias, at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef dilation, int64_t groups) -> at::Tensor {
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_conv2d", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_conv2d(input, weight, bias, stride, padding, dilation, groups);
    };
    return wrap(dispatch_npu_conv2d(_r.tensor(0), _r.tensor(1), _r.optionalTensor(2), _r.intlist(3), _r.intlist(4), _r.intlist(5), _r.toInt64(6)));
  } else {
    // aten::npu_conv2d.out(Tensor input, Tensor weight, Tensor? bias, int[] stride, int[] padding, int[] dilation, int groups, *, Tensor(a!) out) -> Tensor(a!)
    
    auto dispatch_npu_conv2d_out = [](const at::Tensor & input, const at::Tensor & weight, const c10::optional<at::Tensor> & bias, at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef dilation, int64_t groups, at::Tensor out) -> at::Tensor {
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
  if (_r.isNone(7)) {
    // aten::npu_conv3d(Tensor input, Tensor weight, Tensor? bias, int[] stride, int[] padding, int[] dilation, int groups) -> Tensor
    
    auto dispatch_npu_conv3d = [](const at::Tensor & input, const at::Tensor & weight, const c10::optional<at::Tensor> & bias, at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef dilation, int64_t groups) -> at::Tensor {
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_conv3d", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_conv3d(input, weight, bias, stride, padding, dilation, groups);
    };
    return wrap(dispatch_npu_conv3d(_r.tensor(0), _r.tensor(1), _r.optionalTensor(2), _r.intlist(3), _r.intlist(4), _r.intlist(5), _r.toInt64(6)));
  } else {
    // aten::npu_conv3d.out(Tensor input, Tensor weight, Tensor? bias, int[] stride, int[] padding, int[] dilation, int groups, *, Tensor(a!) out) -> Tensor(a!)
    
    auto dispatch_npu_conv3d_out = [](const at::Tensor & input, const at::Tensor & weight, const c10::optional<at::Tensor> & bias, at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef dilation, int64_t groups, at::Tensor out) -> at::Tensor {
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
  // aten::npu_conv_transpose2d(Tensor input, Tensor weight, Tensor? bias, int[] padding, int[] output_padding, int[] stride, int[] dilation, int groups) -> Tensor
  
  auto dispatch_npu_conv_transpose2d = [](const at::Tensor & input, const at::Tensor & weight, const c10::optional<at::Tensor> & bias, at::IntArrayRef padding, at::IntArrayRef output_padding, at::IntArrayRef stride, at::IntArrayRef dilation, int64_t groups) -> at::Tensor {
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
  // aten::npu_convolution(Tensor input, Tensor weight, Tensor? bias, int[] stride, int[] padding, int[] dilation, int groups) -> Tensor
  
  auto dispatch_npu_convolution = [](const at::Tensor & input, const at::Tensor & weight, const c10::optional<at::Tensor> & bias, at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef dilation, int64_t groups) -> at::Tensor {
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
  // aten::npu_convolution_transpose(Tensor input, Tensor weight, Tensor? bias, int[] padding, int[] output_padding, int[] stride, int[] dilation, int groups) -> Tensor
  
  auto dispatch_npu_convolution_transpose = [](const at::Tensor & input, const at::Tensor & weight, const c10::optional<at::Tensor> & bias, at::IntArrayRef padding, at::IntArrayRef output_padding, at::IntArrayRef stride, at::IntArrayRef dilation, int64_t groups) -> at::Tensor {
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
  // aten::npu_deformable_conv2d(Tensor input, Tensor weight, Tensor offset, Tensor? bias, int[2] kernel_size, int[] stride, int[] padding, int[] dilation=[1,1,1,1], int groups=1, int deformable_groups=1, bool modulated=True) -> (Tensor, Tensor)
  
  auto dispatch_npu_deformable_conv2d = [](const at::Tensor & input, const at::Tensor & weight, const at::Tensor & offset, const c10::optional<at::Tensor> & bias, at::IntArrayRef kernel_size, at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef dilation, int64_t groups, int64_t deformable_groups, bool modulated) -> ::std::tuple<at::Tensor,at::Tensor> {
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
  // aten::npu_deformable_conv2dbk(Tensor input, Tensor grad_output, Tensor offset_out, Tensor weight, Tensor offset, int[2] kernel_size, int[] stride, int[] padding, int[] dilation=[1,1,1,1], int groups=1, int deformable_groups=1, bool modulated=True) -> (Tensor, Tensor, Tensor, Tensor)
  
  auto dispatch_npu_deformable_conv2dbk = [](const at::Tensor & input, const at::Tensor & grad_output, const at::Tensor & offset_out, const at::Tensor & weight, const at::Tensor & offset, at::IntArrayRef kernel_size, at::IntArrayRef stride, at::IntArrayRef padding, at::IntArrayRef dilation, int64_t groups, int64_t deformable_groups, bool modulated) -> ::std::tuple<at::Tensor,at::Tensor,at::Tensor,at::Tensor> {
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_deformable_conv2dbk", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_deformable_conv2dbk(input, grad_output, offset_out, weight, offset, kernel_size, stride, padding, dilation, groups, deformable_groups, modulated);
  };
  return wrap(dispatch_npu_deformable_conv2dbk(_r.tensor(0), _r.tensor(1), _r.tensor(2), _r.tensor(3), _r.tensor(4), _r.intlist(5), _r.intlist(6), _r.intlist(7), _r.intlist(8), _r.toInt64(9), _r.toInt64(10), _r.toBool(11)));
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
  // aten::npu_dropout_do_mask(Tensor self, Tensor mask, float p) -> (Tensor, Tensor)
  
  auto dispatch_npu_dropout_do_mask = [](const at::Tensor & self, const at::Tensor & mask, double p) -> ::std::tuple<at::Tensor,at::Tensor> {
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
  // aten::npu_dropout_gen_mask(int[] size, float p, *, ScalarType? dtype=None, Layout? layout=None, Device? device=None, bool? pin_memory=None) -> Tensor
  
  auto dispatch_npu_dropout_gen_mask = [](at::IntArrayRef size, double p, c10::optional<at::ScalarType> dtype, c10::optional<at::Layout> layout, c10::optional<at::Device> device, c10::optional<bool> pin_memory) -> at::Tensor {
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_dropout_gen_mask", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_dropout_gen_mask(size, p, dtype, layout, device, pin_memory);
  };
  return wrap(dispatch_npu_dropout_gen_mask(_r.intlist(0), _r.toDouble(1), _r.scalartype(2), _r.layoutOptional(3), _r.device(4), _r.toBool(5)));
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
  // aten::npu_dropout_with_add_softmax(Tensor self, Tensor x1, Scalar alpha, float prob, int dim) -> (Tensor, Tensor, Tensor)
  
  auto dispatch_npu_dropout_with_add_softmax = [](const at::Tensor & self, const at::Tensor & x1, at::Scalar alpha, double prob, int64_t dim) -> ::std::tuple<at::Tensor,at::Tensor,at::Tensor> {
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
  // aten::npu_dtype_cast(Tensor self, ScalarType dtype) -> Tensor
  
  auto dispatch_npu_dtype_cast = [](const at::Tensor & self, at::ScalarType dtype) -> at::Tensor {
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_dtype_cast", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_dtype_cast(self, dtype);
  };
  return wrap(dispatch_npu_dtype_cast(_r.tensor(0), _r.scalartype(1)));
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
  switch (_r.idx) {
    case 0: {
      // aten::npu_format_cast.Tensor(Tensor self, Tensor dst) -> Tensor
      
      auto dispatch_npu_format_cast = [](const at::Tensor & self, const at::Tensor & dst) -> at::Tensor {
        pybind11::gil_scoped_release no_gil;
        RECORD_FUNCTION("npu_format_cast", std::vector<c10::IValue>({}));
        return at_npu::native::NPUNativeFunctions::npu_format_cast(self, dst);
      };
      return wrap(dispatch_npu_format_cast(_r.tensor(0), _r.tensor(1)));
    }
    case 1: {
      // aten::npu_format_cast(Tensor self, int acl_format) -> Tensor
      
      auto dispatch_npu_format_cast = [](const at::Tensor & self, int64_t acl_format) -> at::Tensor {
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
  switch (_r.idx) {
    case 0: {
      // aten::npu_format_cast_(Tensor(a!) self, Tensor src) -> Tensor(a!)
      
      auto dispatch_npu_format_cast_ = [](at::Tensor self, const at::Tensor & src) -> at::Tensor {
        pybind11::gil_scoped_release no_gil;
        RECORD_FUNCTION("npu_format_cast_", std::vector<c10::IValue>({}));
        return at_npu::native::NPUNativeFunctions::npu_format_cast_(self, src);
      };
      return wrap(dispatch_npu_format_cast_(_r.tensor(0), _r.tensor(1)));
    }
    case 1: {
      // aten::npu_format_cast_.acl_format(Tensor(a!) self, int acl_format) -> Tensor(a!)
      
      auto dispatch_npu_format_cast_ = [](at::Tensor self, int64_t acl_format) -> at::Tensor {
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
// npu_get_float_status
static PyObject * THPVariable_npu_get_float_status(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_get_float_status(Tensor input)",
  }, /*traceable=*/true);
  torch::ParsedArgs<1> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  // aten::npu_get_float_status(Tensor self) -> Tensor
  
  auto dispatch_npu_get_float_status = [](const at::Tensor & self) -> at::Tensor {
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
  // aten::npu_giou(Tensor self, Tensor gtboxes, bool trans=False, bool is_cross=False, int mode=0) -> Tensor
  
  auto dispatch_npu_giou = [](const at::Tensor & self, const at::Tensor & gtboxes, bool trans, bool is_cross, int64_t mode) -> at::Tensor {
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
  // aten::npu_grid_assign_positive(Tensor self, Tensor overlaps, Tensor box_responsible_flags, Tensor max_overlaps, Tensor argmax_overlaps, Tensor gt_max_overlaps, Tensor gt_argmax_overlaps, int num_gts, float pos_iou_thr, float min_pos_iou, bool gt_max_assign_all) -> Tensor
  
  auto dispatch_npu_grid_assign_positive = [](const at::Tensor & self, const at::Tensor & overlaps, const at::Tensor & box_responsible_flags, const at::Tensor & max_overlaps, const at::Tensor & argmax_overlaps, const at::Tensor & gt_max_overlaps, const at::Tensor & gt_argmax_overlaps, int64_t num_gts, double pos_iou_thr, double min_pos_iou, bool gt_max_assign_all) -> at::Tensor {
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
  // aten::npu_gru(Tensor input, Tensor hx, Tensor weight_input, Tensor weight_hidden, Tensor bias_input, Tensor bias_hidden, Tensor seq_length, bool has_biases, int num_layers, float dropout, bool train, bool bidirectional, bool batch_first) -> Tensor[]
  
  auto dispatch_npu_gru = [](const at::Tensor & input, const at::Tensor & hx, const at::Tensor & weight_input, const at::Tensor & weight_hidden, const at::Tensor & bias_input, const at::Tensor & bias_hidden, const at::Tensor & seq_length, bool has_biases, int64_t num_layers, double dropout, bool train, bool bidirectional, bool batch_first) -> ::std::vector<at::Tensor> {
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_gru", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_gru(input, hx, weight_input, weight_hidden, bias_input, bias_hidden, seq_length, has_biases, num_layers, dropout, train, bidirectional, batch_first);
  };
  return wrap(dispatch_npu_gru(_r.tensor(0), _r.tensor(1), _r.tensor(2), _r.tensor(3), _r.tensor(4), _r.tensor(5), _r.tensor(6), _r.toBool(7), _r.toInt64(8), _r.toDouble(9), _r.toBool(10), _r.toBool(11), _r.toBool(12)));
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
  // aten::npu_ifmr(Tensor data, Tensor data_min, Tensor data_max, Tensor cumsum, float min_percentile, float max_percentile, float search_start, float search_end, float search_step, bool with_offset) -> (Tensor, Tensor)
  
  auto dispatch_npu_ifmr = [](const at::Tensor & data, const at::Tensor & data_min, const at::Tensor & data_max, const at::Tensor & cumsum, double min_percentile, double max_percentile, double search_start, double search_end, double search_step, bool with_offset) -> ::std::tuple<at::Tensor,at::Tensor> {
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
  if (_r.isNone(9)) {
    // aten::npu_indexing(Tensor self, int[] begin, int[] end, int[] strides, int begin_mask=0, int end_mask=0, int ellipsis_mask=0, int new_axis_mask=0, int shrink_axis_mask=0) -> Tensor
    
    auto dispatch_npu_indexing = [](const at::Tensor & self, at::IntArrayRef begin, at::IntArrayRef end, at::IntArrayRef strides, int64_t begin_mask, int64_t end_mask, int64_t ellipsis_mask, int64_t new_axis_mask, int64_t shrink_axis_mask) -> at::Tensor {
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_indexing", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_indexing(self, begin, end, strides, begin_mask, end_mask, ellipsis_mask, new_axis_mask, shrink_axis_mask);
    };
    return wrap(dispatch_npu_indexing(_r.tensor(0), _r.intlist(1), _r.intlist(2), _r.intlist(3), _r.toInt64(4), _r.toInt64(5), _r.toInt64(6), _r.toInt64(7), _r.toInt64(8)));
  } else {
    // aten::npu_indexing.out(Tensor self, int[] begin, int[] end, int[] strides, int begin_mask=0, int end_mask=0, int ellipsis_mask=0, int new_axis_mask=0, int shrink_axis_mask=0, *, Tensor(a!) out) -> Tensor(a!)
    
    auto dispatch_npu_indexing_out = [](const at::Tensor & self, at::IntArrayRef begin, at::IntArrayRef end, at::IntArrayRef strides, int64_t begin_mask, int64_t end_mask, int64_t ellipsis_mask, int64_t new_axis_mask, int64_t shrink_axis_mask, at::Tensor out) -> at::Tensor {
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
  // aten::npu_iou(Tensor bboxes, Tensor gtboxes, int mode=0) -> Tensor
  
  auto dispatch_npu_iou = [](const at::Tensor & bboxes, const at::Tensor & gtboxes, int64_t mode) -> at::Tensor {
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
  // aten::npu_layer_norm_eval(Tensor input, int[] normalized_shape, Tensor? weight=None, Tensor? bias=None, float eps=1e-05) -> Tensor
  
  auto dispatch_npu_layer_norm_eval = [](const at::Tensor & input, at::IntArrayRef normalized_shape, const c10::optional<at::Tensor> & weight, const c10::optional<at::Tensor> & bias, double eps) -> at::Tensor {
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_layer_norm_eval", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_layer_norm_eval(input, normalized_shape, weight, bias, eps);
  };
  return wrap(dispatch_npu_layer_norm_eval(_r.tensor(0), _r.intlist(1), _r.optionalTensor(2), _r.optionalTensor(3), _r.toDouble(4)));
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
  // aten::npu_linear(Tensor input, Tensor weight, Tensor? bias=None) -> Tensor
  
  auto dispatch_npu_linear = [](const at::Tensor & input, const at::Tensor & weight, const c10::optional<at::Tensor> & bias) -> at::Tensor {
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
  // aten::npu_lstm(Tensor input, Tensor weight, Tensor bias, Tensor seqMask, Tensor h, Tensor c, bool has_biases, int num_layers, float dropout, bool train, bool bidirectional, bool batch_first, bool flagSeq, bool direction) -> Tensor[]
  
  auto dispatch_npu_lstm = [](const at::Tensor & input, const at::Tensor & weight, const at::Tensor & bias, const at::Tensor & seqMask, const at::Tensor & h, const at::Tensor & c, bool has_biases, int64_t num_layers, double dropout, bool train, bool bidirectional, bool batch_first, bool flagSeq, bool direction) -> ::std::vector<at::Tensor> {
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_lstm", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_lstm(input, weight, bias, seqMask, h, c, has_biases, num_layers, dropout, train, bidirectional, batch_first, flagSeq, direction);
  };
  return wrap(dispatch_npu_lstm(_r.tensor(0), _r.tensor(1), _r.tensor(2), _r.tensor(3), _r.tensor(4), _r.tensor(5), _r.toBool(6), _r.toInt64(7), _r.toDouble(8), _r.toBool(9), _r.toBool(10), _r.toBool(11), _r.toBool(12), _r.toBool(13)));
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
  // aten::npu_masked_fill_range(Tensor self, Tensor start, Tensor end, Tensor value, int axis=-1) -> Tensor
  
  auto dispatch_npu_masked_fill_range = [](const at::Tensor & self, const at::Tensor & start, const at::Tensor & end, const at::Tensor & value, int64_t axis) -> at::Tensor {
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
  switch (_r.idx) {
    case 0: {
      // aten::npu_max.dim(Tensor self, int dim, bool keepdim=False) -> (Tensor values, Tensor indices)
      
      auto dispatch_npu_max = [](const at::Tensor & self, int64_t dim, bool keepdim) -> ::std::tuple<at::Tensor,at::Tensor> {
        pybind11::gil_scoped_release no_gil;
        RECORD_FUNCTION("npu_max", std::vector<c10::IValue>({}));
        return at_npu::native::NPUNativeFunctions::npu_max(self, dim, keepdim);
      };
      return wrap(&NamedTuple, dispatch_npu_max(_r.tensor(0), _r.toInt64(1), _r.toBool(2)));
    }
    case 1: {
      // aten::npu_max.names_dim(Tensor self, Dimname dim, bool keepdim=False) -> (Tensor values, Tensor indices)
      
      auto dispatch_npu_max = [](const at::Tensor & self, at::Dimname dim, bool keepdim) -> ::std::tuple<at::Tensor,at::Tensor> {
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
  switch (_r.idx) {
    case 0: {
      // aten::npu_min.dim(Tensor self, int dim, bool keepdim=False) -> (Tensor values, Tensor indices)
      
      auto dispatch_npu_min = [](const at::Tensor & self, int64_t dim, bool keepdim) -> ::std::tuple<at::Tensor,at::Tensor> {
        pybind11::gil_scoped_release no_gil;
        RECORD_FUNCTION("npu_min", std::vector<c10::IValue>({}));
        return at_npu::native::NPUNativeFunctions::npu_min(self, dim, keepdim);
      };
      return wrap(&NamedTuple, dispatch_npu_min(_r.tensor(0), _r.toInt64(1), _r.toBool(2)));
    }
    case 1: {
      // aten::npu_min.names_dim(Tensor self, Dimname dim, bool keepdim=False) -> (Tensor values, Tensor indices)
      
      auto dispatch_npu_min = [](const at::Tensor & self, at::Dimname dim, bool keepdim) -> ::std::tuple<at::Tensor,at::Tensor> {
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
  // aten::npu_mish(Tensor self) -> Tensor
  
  auto dispatch_npu_mish = [](const at::Tensor & self) -> at::Tensor {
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
  // aten::npu_multi_head_attention(Tensor query, Tensor key, Tensor value, Tensor query_weight, Tensor key_weight, Tensor value_weight, Tensor attn_mask, Tensor out_proj_weight, Tensor? query_bias, Tensor? key_bias, Tensor? value_bias, Tensor? out_proj_bias, Tensor? dropout_mask, int attn_head_num, int attn_dim_per_head, int src_len, int tgt_len, float dropout_prob, bool softmax_use_float) -> Tensor[]
  
  auto dispatch_npu_multi_head_attention = [](const at::Tensor & query, const at::Tensor & key, const at::Tensor & value, const at::Tensor & query_weight, const at::Tensor & key_weight, const at::Tensor & value_weight, const at::Tensor & attn_mask, const at::Tensor & out_proj_weight, const c10::optional<at::Tensor> & query_bias, const c10::optional<at::Tensor> & key_bias, const c10::optional<at::Tensor> & value_bias, const c10::optional<at::Tensor> & out_proj_bias, const c10::optional<at::Tensor> & dropout_mask, int64_t attn_head_num, int64_t attn_dim_per_head, int64_t src_len, int64_t tgt_len, double dropout_prob, bool softmax_use_float) -> ::std::vector<at::Tensor> {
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
  // aten::npu_nms_rotated(Tensor self, Tensor scores, float iou_threshold, float scores_threshold=0, int max_output_size=-1, int mode=0) -> (Tensor, Tensor)
  
  auto dispatch_npu_nms_rotated = [](const at::Tensor & self, const at::Tensor & scores, double iou_threshold, double scores_threshold, int64_t max_output_size, int64_t mode) -> ::std::tuple<at::Tensor,at::Tensor> {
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
  // aten::npu_nms_v4(Tensor self, Tensor scores, Scalar max_output_size, Tensor iou_threshold, Tensor scores_threshold, bool pad_to_max_output_size=False) -> (Tensor, Tensor)
  
  auto dispatch_npu_nms_v4 = [](const at::Tensor & self, const at::Tensor & scores, at::Scalar max_output_size, const at::Tensor & iou_threshold, const at::Tensor & scores_threshold, bool pad_to_max_output_size) -> ::std::tuple<at::Tensor,at::Tensor> {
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
  // aten::npu_nms_with_mask(Tensor input, Scalar iou_threshold) -> (Tensor, Tensor, Tensor)
  
  auto dispatch_npu_nms_with_mask = [](const at::Tensor & input, at::Scalar iou_threshold) -> ::std::tuple<at::Tensor,at::Tensor,at::Tensor> {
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
  // aten::npu_normalize_batch(Tensor self, Tensor seq_len, int normalize_type=0) -> Tensor
  
  auto dispatch_npu_normalize_batch = [](const at::Tensor & self, const at::Tensor & seq_len, int64_t normalize_type) -> at::Tensor {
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
  // aten::npu_one_hot(Tensor self, int num_classes=-1, int depth=1, Scalar on_value=1, Scalar off_value=0) -> Tensor
  
  auto dispatch_npu_one_hot = [](const at::Tensor & self, int64_t num_classes, int64_t depth, at::Scalar on_value, at::Scalar off_value) -> at::Tensor {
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
  // aten::npu_pad(Tensor input, int[] paddings) -> Tensor
  
  auto dispatch_npu_pad = [](const at::Tensor & input, at::IntArrayRef paddings) -> at::Tensor {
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
  // aten::npu_ps_roi_pooling(Tensor self, Tensor rois, float spatial_scale, int group_size, int output_dim) -> Tensor
  
  auto dispatch_npu_ps_roi_pooling = [](const at::Tensor & self, const at::Tensor & rois, double spatial_scale, int64_t group_size, int64_t output_dim) -> at::Tensor {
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
  // aten::npu_ptiou(Tensor bboxes, Tensor gtboxes, int mode=0) -> Tensor
  
  auto dispatch_npu_ptiou = [](const at::Tensor & bboxes, const at::Tensor & gtboxes, int64_t mode) -> at::Tensor {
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
  // aten::npu_random_choice_with_mask(Tensor x, int count=256, int seed=0, int seed2=0) -> (Tensor, Tensor)
  
  auto dispatch_npu_random_choice_with_mask = [](const at::Tensor & x, int64_t count, int64_t seed, int64_t seed2) -> ::std::tuple<at::Tensor,at::Tensor> {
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
  if (_r.isNone(3)) {
    // aten::npu_reshape(Tensor self, int[] shape, bool can_refresh=False) -> Tensor
    
    auto dispatch_npu_reshape = [](const at::Tensor & self, at::IntArrayRef shape, bool can_refresh) -> at::Tensor {
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_reshape", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_reshape(self, shape, can_refresh);
    };
    return wrap(dispatch_npu_reshape(_r.tensor(0), _r.intlist(1), _r.toBool(2)));
  } else {
    // aten::npu_reshape.out(Tensor self, int[] shape, bool can_refresh=False, *, Tensor(a!) out) -> Tensor(a!)
    
    auto dispatch_npu_reshape_out = [](const at::Tensor & self, at::IntArrayRef shape, bool can_refresh, at::Tensor out) -> at::Tensor {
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
  // aten::npu_roi_align(Tensor self, Tensor rois, float spatial_scale, int pooled_height, int pooled_width, int sample_num, int roi_end_mode) -> Tensor
  
  auto dispatch_npu_roi_align = [](const at::Tensor & self, const at::Tensor & rois, double spatial_scale, int64_t pooled_height, int64_t pooled_width, int64_t sample_num, int64_t roi_end_mode) -> at::Tensor {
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
  // aten::npu_roi_alignbk(Tensor self, Tensor rois, int[] xdiff_shape, int pooled_width, int pooled_height, float spatial_scale, int sample_num, int? roi_end_mode=None) -> Tensor
  
  auto dispatch_npu_roi_alignbk = [](const at::Tensor & self, const at::Tensor & rois, at::IntArrayRef xdiff_shape, int64_t pooled_width, int64_t pooled_height, double spatial_scale, int64_t sample_num, c10::optional<int64_t> roi_end_mode) -> at::Tensor {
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
  // aten::npu_rotated_box_decode(Tensor self, Tensor deltas, Tensor weight) -> Tensor
  
  auto dispatch_npu_rotated_box_decode = [](const at::Tensor & self, const at::Tensor & deltas, const at::Tensor & weight) -> at::Tensor {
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
  // aten::npu_rotated_box_encode(Tensor self, Tensor gt_bboxes, Tensor weight) -> Tensor
  
  auto dispatch_npu_rotated_box_encode = [](const at::Tensor & self, const at::Tensor & gt_bboxes, const at::Tensor & weight) -> at::Tensor {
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
  // aten::npu_rotated_iou(Tensor self, Tensor query_boxes, bool trans=False, int mode=0, bool is_cross=True, float v_threshold=0.0, float e_threshold=0.0) -> Tensor
  
  auto dispatch_npu_rotated_iou = [](const at::Tensor & self, const at::Tensor & query_boxes, bool trans, int64_t mode, bool is_cross, double v_threshold, double e_threshold) -> at::Tensor {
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
  // aten::npu_rotated_overlaps(Tensor self, Tensor query_boxes, bool trans=False) -> Tensor
  
  auto dispatch_npu_rotated_overlaps = [](const at::Tensor & self, const at::Tensor & query_boxes, bool trans) -> at::Tensor {
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_rotated_overlaps", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_rotated_overlaps(self, query_boxes, trans);
  };
  return wrap(dispatch_npu_rotated_overlaps(_r.tensor(0), _r.tensor(1), _r.toBool(2)));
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
  // aten::npu_scatter(Tensor self, Tensor indices, Tensor updates, int dim) -> Tensor
  
  auto dispatch_npu_scatter = [](const at::Tensor & self, const at::Tensor & indices, const at::Tensor & updates, int64_t dim) -> at::Tensor {
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_scatter", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_scatter(self, indices, updates, dim);
  };
  return wrap(dispatch_npu_scatter(_r.tensor(0), _r.tensor(1), _r.tensor(2), _r.toInt64(3)));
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
  // aten::npu_silu(Tensor self) -> Tensor
  
  auto dispatch_npu_silu = [](const at::Tensor & self) -> at::Tensor {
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
  // aten::npu_silu_(Tensor(a!) self) -> Tensor(a!)
  
  auto dispatch_npu_silu_ = [](at::Tensor self) -> at::Tensor {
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
  if (_r.isNone(3)) {
    // aten::npu_slice(Tensor self, int[] offsets, int[] size) -> Tensor
    
    auto dispatch_npu_slice = [](const at::Tensor & self, at::IntArrayRef offsets, at::IntArrayRef size) -> at::Tensor {
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_slice", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_slice(self, offsets, size);
    };
    return wrap(dispatch_npu_slice(_r.tensor(0), _r.intlist(1), _r.intlist(2)));
  } else {
    // aten::npu_slice.out(Tensor self, int[] offsets, int[] size, *, Tensor(a!) out) -> Tensor(a!)
    
    auto dispatch_npu_slice_out = [](const at::Tensor & self, at::IntArrayRef offsets, at::IntArrayRef size, at::Tensor out) -> at::Tensor {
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
  // aten::npu_softmax_cross_entropy_with_logits(Tensor self, Tensor labels) -> Tensor
  
  auto dispatch_npu_softmax_cross_entropy_with_logits = [](const at::Tensor & self, const at::Tensor & labels) -> at::Tensor {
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
  if (_r.isNone(3)) {
    // aten::npu_sort_v2(Tensor self, int dim=-1, bool descending=False) -> Tensor
    
    auto dispatch_npu_sort_v2 = [](const at::Tensor & self, int64_t dim, bool descending) -> at::Tensor {
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_sort_v2", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_sort_v2(self, dim, descending);
    };
    return wrap(dispatch_npu_sort_v2(_r.tensor(0), _r.toInt64(1), _r.toBool(2)));
  } else {
    // aten::npu_sort_v2.out(Tensor self, int dim=-1, bool descending=False, *, Tensor(a!) out) -> Tensor(a!)
    
    auto dispatch_npu_sort_v2_out = [](const at::Tensor & self, int64_t dim, bool descending, at::Tensor out) -> at::Tensor {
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
  // aten::npu_stride_add(Tensor self, Tensor other, Scalar offset1, Scalar offset2, Scalar c1_len) -> Tensor
  
  auto dispatch_npu_stride_add = [](const at::Tensor & self, const at::Tensor & other, at::Scalar offset1, at::Scalar offset2, at::Scalar c1_len) -> at::Tensor {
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
  if (_r.isNone(4)) {
    // aten::npu_stride_copy(Tensor self, int[] shape, int[] stride, Scalar storage_offset) -> Tensor
    
    auto dispatch_npu_stride_copy = [](const at::Tensor & self, at::IntArrayRef shape, at::IntArrayRef stride, at::Scalar storage_offset) -> at::Tensor {
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_stride_copy", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_stride_copy(self, shape, stride, storage_offset);
    };
    return wrap(dispatch_npu_stride_copy(_r.tensor(0), _r.intlist(1), _r.intlist(2), _r.scalar(3)));
  } else {
    // aten::npu_stride_copy.out(Tensor self, int[] shape, int[] stride, Scalar storage_offset, *, Tensor(a!) out) -> Tensor(a!)
    
    auto dispatch_npu_stride_copy_out = [](const at::Tensor & self, at::IntArrayRef shape, at::IntArrayRef stride, at::Scalar storage_offset, at::Tensor out) -> at::Tensor {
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
  // aten::npu_sub_sample(Tensor self, int per_images, float positive_fraction) -> Tensor
  
  auto dispatch_npu_sub_sample = [](const at::Tensor & self, int64_t per_images, double positive_fraction) -> at::Tensor {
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
    "npu_transpose(Tensor input, IntArrayRef perm, *, Tensor out=None)",
  }, /*traceable=*/true);
  torch::ParsedArgs<3> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  if (_r.isNone(2)) {
    // aten::npu_transpose(Tensor self, int[] perm) -> Tensor
    
    auto dispatch_npu_transpose = [](const at::Tensor & self, at::IntArrayRef perm) -> at::Tensor {
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_transpose", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_transpose(self, perm);
    };
    return wrap(dispatch_npu_transpose(_r.tensor(0), _r.intlist(1)));
  } else {
    // aten::npu_transpose.out(Tensor self, int[] perm, *, Tensor(a!) out) -> Tensor(a!)
    
    auto dispatch_npu_transpose_out = [](const at::Tensor & self, at::IntArrayRef perm, at::Tensor out) -> at::Tensor {
      pybind11::gil_scoped_release no_gil;
      RECORD_FUNCTION("npu_transpose_out", std::vector<c10::IValue>({}));
      return at_npu::native::NPUNativeFunctions::npu_transpose_out(self, perm, out);
    };
    return wrap(dispatch_npu_transpose_out(_r.tensor(0), _r.intlist(1), _r.tensor(2)));
  }
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}
// npu_transpose_to_contiguous
static PyObject * THPVariable_npu_transpose_to_contiguous(PyObject* self_, PyObject* args, PyObject* kwargs)
{
  HANDLE_TH_ERRORS
  static torch::PythonArgParser parser({
    "npu_transpose_to_contiguous(Tensor input)",
  }, /*traceable=*/true);
  torch::ParsedArgs<1> parsed_args;
  auto _r = parser.parse(nullptr, args, kwargs, parsed_args);
  // aten::npu_transpose_to_contiguous(Tensor self) -> Tensor
  
  auto dispatch_npu_transpose_to_contiguous = [](const at::Tensor & self) -> at::Tensor {
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("npu_transpose_to_contiguous", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::npu_transpose_to_contiguous(self);
  };
  return wrap(dispatch_npu_transpose_to_contiguous(_r.tensor(0)));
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
  // aten::npu_yolo_boxes_encode(Tensor self, Tensor gt_bboxes, Tensor stride, bool performance_mode=False) -> Tensor
  
  auto dispatch_npu_yolo_boxes_encode = [](const at::Tensor & self, const at::Tensor & gt_bboxes, const at::Tensor & stride, bool performance_mode) -> at::Tensor {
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
  // aten::one_(Tensor(a!) self) -> Tensor(a!)
  
  auto dispatch_one_ = [](at::Tensor self) -> at::Tensor {
    pybind11::gil_scoped_release no_gil;
    RECORD_FUNCTION("one_", std::vector<c10::IValue>({}));
    return at_npu::native::NPUNativeFunctions::one_(self);
  };
  return wrap(dispatch_one_(_r.tensor(0)));
  Py_RETURN_NONE;
  END_HANDLE_TH_ERRORS
}

}} // namespace torch_npu::autograd
