#include <ATen/core/dispatch/Dispatcher.h>
#include <ATen/core/LegacyTypeDispatch.h>
#include <ATen/native/CPUFallback.h>
#include <torch/library.h>
#include "torch_npu/csrc/core/npu/NPUException.h"

#include <ATen/ops/_foreach_abs_native.h>
#include <ATen/ops/_foreach_acos_native.h>
#include <ATen/ops/_foreach_add_native.h>
#include <ATen/ops/_foreach_addcdiv_native.h>
#include <ATen/ops/_foreach_addcmul_native.h>
#include <ATen/ops/_foreach_asin_native.h>
#include <ATen/ops/_foreach_atan_native.h>
#include <ATen/ops/_foreach_ceil_native.h>
#include <ATen/ops/_foreach_clamp_max_native.h>
#include <ATen/ops/_foreach_clamp_min_native.h>
#include <ATen/ops/_foreach_cos_native.h>
#include <ATen/ops/_foreach_cosh_native.h>
#include <ATen/ops/_foreach_div_native.h>
#include <ATen/ops/_foreach_erf_native.h>
#include <ATen/ops/_foreach_erfc_native.h>
#include <ATen/ops/_foreach_exp_native.h>
#include <ATen/ops/_foreach_expm1_native.h>
#include <ATen/ops/_foreach_floor_native.h>
#include <ATen/ops/_foreach_frac_native.h>
#include <ATen/ops/_foreach_lerp_native.h>
#include <ATen/ops/_foreach_lgamma_native.h>
#include <ATen/ops/_foreach_log10_native.h>
#include <ATen/ops/_foreach_log1p_native.h>
#include <ATen/ops/_foreach_log2_native.h>
#include <ATen/ops/_foreach_log_native.h>
#include <ATen/ops/_foreach_maximum_native.h>
#include <ATen/ops/_foreach_minimum_native.h>
#include <ATen/ops/_foreach_mul_native.h>
#include <ATen/ops/_foreach_neg_native.h>
#include <ATen/ops/_foreach_norm_native.h>
#include <ATen/ops/_foreach_pow_native.h>
#include <ATen/ops/_foreach_reciprocal_native.h>
#include <ATen/ops/_foreach_round_native.h>
#include <ATen/ops/_foreach_sigmoid_native.h>
#include <ATen/ops/_foreach_sin_native.h>
#include <ATen/ops/_foreach_sinh_native.h>
#include <ATen/ops/_foreach_sqrt_native.h>
#include <ATen/ops/_foreach_sub_native.h>
#include <ATen/ops/_foreach_tan_native.h>
#include <ATen/ops/_foreach_tanh_native.h>
#include <ATen/ops/_foreach_trunc_native.h>
#include <ATen/ops/_foreach_zero_native.h>

/*
 * This file implements a variable fallback kernel for custom operators.
 * Since tensors always have the Autograd set, but custom operators
 * usually don't have a kernel registered for Autograd, the dispatcher
 * will call into this fallback kernel instead.
 * Note that this is not a correct autograd implementation. It will just
 * fallthrough to the custom operator implementation.
 * If you want a custom operator to work with autograd, you need to use
 * autograd::Function so that the custom operator implementation knows how to
 * do autograd.
 * Note also that ops from native_functions.yaml register their own variable
 * kernels, so this is never called for them.
 */

using c10::OperatorHandle;
using c10::Stack;
using c10::DispatchKey;
using c10::DispatchKeySet;
using c10::Dispatcher;
using c10::KernelFunction;

namespace {

// Register fallthrough for Autograd backends dispatch keys
// NB: But not the private use ones; maybe the extension wants
// to override it themselves!

// (Ascend) TORCH_LIBRARY_IMPL
TORCH_LIBRARY_IMPL(_, AutogradPrivateUse1, m){
  m.fallback(torch::CppFunction::makeFallthrough());
}

void npu_cpu_fallback(const c10::OperatorHandle& op, torch::jit::Stack* stack) {
  TORCH_NPU_WARN_ONCE("The operator '",
                      op.schema().operator_name(),
                      "' is not currently supported ",
                      "on the NPU backend and will fall back to run on the CPU.",
                      " This may have performance implications.");
  at::native::cpu_fallback(op, stack);

}

TORCH_LIBRARY_IMPL(_, PrivateUse1, m) {
  m.fallback(torch::CppFunction::makeFromBoxedFunction<&npu_cpu_fallback>());
}

#define FOREACH_IMPL_WITHOUT_OVERLOAD(NAME)                               \
  m.impl("_foreach_"#NAME, at::native::foreach_tensor_##NAME##_slow);     \
  m.impl("_foreach_"#NAME"_", at::native::foreach_tensor_##NAME##_slow_);

#define FOREACH_IMPL_WITH_SCALAR_LIST_SCALARLIST(NAME)                                                 \
  m.impl("_foreach_"#NAME".Scalar", at::native::foreach_tensor_##NAME##_scalar_kernel_slow);           \
  m.impl("_foreach_"#NAME"_.Scalar", at::native::foreach_tensor_##NAME##_scalar_kernel_slow_);         \
  m.impl("_foreach_"#NAME".List", at::native::foreach_tensor_##NAME##_list_kernel_slow);               \
  m.impl("_foreach_"#NAME"_.List", at::native::foreach_tensor_##NAME##_list_kernel_slow_);             \
  m.impl("_foreach_"#NAME".ScalarList", at::native::foreach_tensor_##NAME##_scalarlist_kernel_slow);   \
  m.impl("_foreach_"#NAME"_.ScalarList", at::native::foreach_tensor_##NAME##_scalarlist_kernel_slow_);

#define FOREACH_IMPL_WITH_SCALAR_SCALARLIST_TENSOR(NAME)                                         \
  m.impl("_foreach_"#NAME".Scalar", at::native::foreach_tensor_##NAME##_scalar_slow);            \
  m.impl("_foreach_"#NAME"_.Scalar", at::native::foreach_tensor_##NAME##_scalar_slow_);          \
  m.impl("_foreach_"#NAME".ScalarList", at::native::foreach_tensor_##NAME##_scalarlist_slow);    \
  m.impl("_foreach_"#NAME"_.ScalarList", at::native::foreach_tensor_##NAME##_scalarlist_slow_);  \
  m.impl("_foreach_"#NAME".Tensor", at::native::foreach_tensor_##NAME##_tensor_slow);            \
  m.impl("_foreach_"#NAME"_.Tensor", at::native::foreach_tensor_##NAME##_tensor_slow_);

TORCH_LIBRARY_IMPL(aten, PrivateUse1, m) {
  FOREACH_IMPL_WITH_SCALAR_LIST_SCALARLIST(add)
  FOREACH_IMPL_WITH_SCALAR_LIST_SCALARLIST(sub)
  FOREACH_IMPL_WITH_SCALAR_LIST_SCALARLIST(mul)
  FOREACH_IMPL_WITH_SCALAR_LIST_SCALARLIST(div)
  FOREACH_IMPL_WITH_SCALAR_LIST_SCALARLIST(clamp_min)
  FOREACH_IMPL_WITH_SCALAR_LIST_SCALARLIST(clamp_max)
  FOREACH_IMPL_WITHOUT_OVERLOAD(abs)
  FOREACH_IMPL_WITHOUT_OVERLOAD(cos)
  FOREACH_IMPL_WITHOUT_OVERLOAD(acos)
  FOREACH_IMPL_WITHOUT_OVERLOAD(asin)
  FOREACH_IMPL_WITHOUT_OVERLOAD(atan)
  FOREACH_IMPL_WITHOUT_OVERLOAD(ceil)
  FOREACH_IMPL_WITHOUT_OVERLOAD(cosh)
  FOREACH_IMPL_WITHOUT_OVERLOAD(erf)
  FOREACH_IMPL_WITHOUT_OVERLOAD(erfc)
  FOREACH_IMPL_WITHOUT_OVERLOAD(exp)
  FOREACH_IMPL_WITHOUT_OVERLOAD(expm1)
  FOREACH_IMPL_WITHOUT_OVERLOAD(floor)
  FOREACH_IMPL_WITHOUT_OVERLOAD(frac)
  FOREACH_IMPL_WITHOUT_OVERLOAD(log)
  FOREACH_IMPL_WITHOUT_OVERLOAD(log10)
  FOREACH_IMPL_WITHOUT_OVERLOAD(log1p)
  FOREACH_IMPL_WITHOUT_OVERLOAD(log2)
  FOREACH_IMPL_WITHOUT_OVERLOAD(neg)
  FOREACH_IMPL_WITH_SCALAR_LIST_SCALARLIST(pow)
  FOREACH_IMPL_WITHOUT_OVERLOAD(reciprocal)
  FOREACH_IMPL_WITHOUT_OVERLOAD(round)
  FOREACH_IMPL_WITHOUT_OVERLOAD(sigmoid)
  FOREACH_IMPL_WITHOUT_OVERLOAD(sin)
  FOREACH_IMPL_WITHOUT_OVERLOAD(sinh)
  FOREACH_IMPL_WITHOUT_OVERLOAD(sqrt)
  FOREACH_IMPL_WITHOUT_OVERLOAD(tan)
  FOREACH_IMPL_WITHOUT_OVERLOAD(tanh)
  FOREACH_IMPL_WITHOUT_OVERLOAD(trunc)
  FOREACH_IMPL_WITHOUT_OVERLOAD(sqrt)
  FOREACH_IMPL_WITHOUT_OVERLOAD(tan)
  FOREACH_IMPL_WITHOUT_OVERLOAD(tanh)
  FOREACH_IMPL_WITHOUT_OVERLOAD(lgamma)
  FOREACH_IMPL_WITH_SCALAR_SCALARLIST_TENSOR(addcdiv)
  FOREACH_IMPL_WITH_SCALAR_SCALARLIST_TENSOR(addcmul)

  m.impl("_foreach_lerp.List", at::native::foreach_tensor_ternary_lerp_slow);
  m.impl("_foreach_lerp_.List", at::native::foreach_tensor_ternary_lerp_slow_);
  m.impl("_foreach_lerp.Scalar", at::native::foreach_tensor_lerp_list_kernel_slow);
  m.impl("_foreach_lerp_.Scalar", at::native::foreach_tensor_lerp_list_kernel_slow_);
  m.impl("_foreach_lerp.List", at::native::foreach_tensor_ternary_lerp_slow);

  // foreach_minimum/maximum dispatches to clamp_max/min
  m.impl("_foreach_maximum.Scalar", at::native::foreach_tensor_clamp_max_scalar_kernel_slow);
  m.impl("_foreach_maximum_.Scalar", at::native::foreach_tensor_clamp_max_scalar_kernel_slow_);         
  m.impl("_foreach_maximum.List", at::native::foreach_tensor_clamp_max_list_kernel_slow);         
  m.impl("_foreach_maximum_.List", at::native::foreach_tensor_clamp_max_list_kernel_slow_);             
  m.impl("_foreach_maximum.ScalarList", at::native::foreach_tensor_clamp_max_scalarlist_kernel_slow);
  m.impl("_foreach_maximum_.ScalarList", at::native::foreach_tensor_clamp_max_scalarlist_kernel_slow_);
  m.impl("_foreach_minimum.Scalar", at::native::foreach_tensor_clamp_min_scalar_kernel_slow); 
  m.impl("_foreach_minimum_.Scalar", at::native::foreach_tensor_clamp_min_scalar_kernel_slow_);         
  m.impl("_foreach_minimum.List", at::native::foreach_tensor_clamp_min_list_kernel_slow);         
  m.impl("_foreach_minimum_.List", at::native::foreach_tensor_clamp_min_list_kernel_slow_);             
  m.impl("_foreach_minimum.ScalarList", at::native::foreach_tensor_clamp_min_scalarlist_kernel_slow);
  m.impl("_foreach_minimum_.ScalarList", at::native::foreach_tensor_clamp_min_scalarlist_kernel_slow_);
}

}
