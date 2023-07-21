#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu {
namespace native {

static void _linalg_matrix_norm_checks(const Tensor& A, std::vector<int64_t>& dim, optional<ScalarType> opt_dtype, bool low_precision) {
  // A
  at::native::checkIsMatrix(A, "linalg.matrix_norm");
  at::native::checkFloatingOrComplex(A, "linalg.matrix_norm", /*low_precision*/low_precision);

  // dim
  TORCH_CHECK(dim.size() == 2, "linalg.matrix_norm: dim must be a 2-tuple. Got ", dim);
  // wrap first to identify weird scenarios like A.ndim = 2, dim = (1, -1)
  // dim is modified in place while wrapping it
  maybe_wrap_dims(dim, A.dim());
  TORCH_CHECK(dim[0] != dim[1], "linalg.matrix_norm: dims must be different. Got (", dim[0], ", ", dim[1], ")");

  // dtype
  at::detail::check_linalg_norm_dtype(opt_dtype, A.scalar_type(), "linalg.matrix_norm");
}

at::Tensor &linalg_norm_out_npu_nocheck(
    at::Tensor &out,
    const at::Tensor &self,
    const at::Scalar& ord,
    at::IntArrayRef dim,
    bool keepdim,
    at::optional<at::ScalarType> dtype) {
  at::Tensor fp32Self(self);
  if (self.scalar_type() != at::ScalarType::Float) {
    fp32Self = NPUNativeFunctions::npu_dtype_cast(fp32Self, at::ScalarType::Float);
  }
  auto outputSize = reduce_ops_npu_output_size(fp32Self, dim, keepdim);
  if (outputSize.empty()){
    outputSize.push_back(1);
  }
  at::Tensor resultTemp = OpPreparation::ApplyTensorWithSizes(outputSize, fp32Self.options());
  at::Tensor result = OpPreparation::ApplyTensorWithSizes(outputSize, fp32Self.options());
  auto pvalue = calculate_p(ord);
  OpCommand cmd1;
  cmd1.Name("LpNormReduce")
      .Input(fp32Self)
      .Output(resultTemp)
      .Attr("p", pvalue)
      .Attr("axes", dim)
      .Attr("keepdim", keepdim)
      .Attr("epsilon", static_cast<float>(0))
      .Run();

  OpCommand cmd2;
  cmd2.Name("LpNormUpdate")
      .Input(resultTemp)
      .Output(result)
      .Attr("p", pvalue)
      .Attr("epsilon", static_cast<float>(0))
      .Run();
  // trans dtype for output
  if (result.scalar_type() != dtype) {
    result = NPUNativeFunctions::npu_dtype_cast(result, dtype);
  }
  // until now, can not support resize shape of out correctly,
  // so the shape of out must be equal to outputSize
  out = out.copy_(result);
  return out;
}

at::Tensor NPUNativeFunctions::linalg_matrix_norm(
    const at::Tensor& self,
    const at::Scalar& scalar_ord,
    at::IntArrayRef dim,
    bool keepdim,
    at::optional<at::ScalarType> opt_dtype) {
  auto output_size = reduce_ops_npu_output_size(self, dim, keepdim);
  auto self_ = opt_dtype.has_value() ? self_.to(*opt_dtype) : self;
  at::Tensor out = OpPreparation::ApplyTensorWithSizes(output_size, self.options().dtype(dtype));
  linalg_norm_out_npu_nocheck(out, self_, scalar_ord, dim, keepdim, dtype);
  return out;
}

// at::Tensor NPUNativeFunctions::linalg_matrix_norm(
//     const at::Tensor& A,
//     c10::string_view ord,
//     at::IntArrayRef dim,
//     bool keepdim,
//     at::optional<at::ScalarType> opt_dtype) {
//   // Check ord first as it will be used in the dtype check of A
//   TORCH_CHECK(ord == "fro" || ord == "nuc", "linalg.matrix_norm: Order ", ord, " not supported.");

//   auto dim_ = dim.vec();

//   if (ord == "fro") {
//     return at::linalg_vector_norm(A, 2, dim_, keepdim, opt_dtype);
//   } else {

//   }
// }

// at::Tensor& NPUNativeFunctions::linalg_matrix_norm_out(
//     const at::Tensor& A,
//     const at::Scalar& ord,
//     at::IntArrayRef dim,
//     bool keepdim,
//     at::optional<at::ScalarType> opt_dtype,
//     at::Tensor& result) {
// }

// at::Tensor& NPUNativeFunctions::linalg_matrix_norm_out(
//     const at::Tensor& A,
//     c10::string_view ord,
//     at::IntArrayRef dim,
//     bool keepdim,
//     at::optional<at::ScalarType> opt_dtype,
//     at::Tensor& result) {
// }

// at::Tensor& NPUNativeFunctions::linalg_norm_out(
//     const at::Tensor& X,
//     const at::optional<at::Scalar>& opt_ord,
//     at::OptionalIntArrayRef opt_dim,
//     bool keepdim,
//     at::optional<at::ScalarType> opt_dtype,
//     Tensor& result) {
// }

// at::Tensor& NPUNativeFunctions::linalg_norm_out(
//     const Tensor& X,
//     c10::string_view ord,
//     at::OptionalIntArrayRef opt_dim,
//     bool keepdim,
//     at::optional<at::ScalarType> opt_dtype,
//     Tensor& result) {
// }

at::Tensor NPUNativeFunctions::linalg_norm(
    const at::Tensor& X,
    const at::optional<at::Scalar>& opt_ord,
    at::OptionalIntArrayRef opt_dim,
    bool keepdim,
    at::optional<at::ScalarType> opt_dtype) {
  if (opt_dim.has_value()) {
    TORCH_CHECK(opt_dim->size() == 1 || opt_dim ->size() == 2, "linalg.norm: If ",
              "dim is specified, it must be of length 1 or 2. Got ", *opt_dim);
  } else {
    if (opt_ord.has_value()) {
      TORCH_CHECK(X.dim() == 1 || X.dim() == 2, "linalg.norm: If ",
                  "dim is not specified but ord is, the input must be 1D or 2D. Got ", X.dim(), "D.");
    }
  }

  // If ord=None, we'll always use the 2-norm or frob norm (which are the same) so we go through
  // vector_norm
  if (opt_ord.has_value() &&
       ((opt_dim.has_value() && opt_dim->size() == 2) ||
        (!opt_dim.has_value() && X.dim() == 2))) {
    using Int = IntArrayRef::value_type;
    auto dim = opt_dim.has_value() ? opt_dim.value().vec() : std::vector<Int>{0, 1};
    return NPUNativeFunctions::linalg_matrix_norm(X, *opt_ord, dim, keepdim, opt_dtype);
  } else {
    auto scalar_ord = opt_ord.value_or(Scalar(2.));
    return NPUNativeFunctions::linalg_vector_norm(X, scalar_ord, opt_dim, keepdim, opt_dtype);
  }
}

// at::Tensor NPUNativeFunctions::linalg_norm(
//     const at::Tensor& X,
//     c10::string_view ord,
//     at::OptionalIntArrayRef opt_dim,
//     bool keepdim,
//     at::optional<at::ScalarType> opt_dtype) {
//   if (opt_dim.has_value()) {
//     TORCH_CHECK(opt_dim->size() == 1 || opt_dim ->size() == 2, "linalg.norm: If ",
//               "dim is specified, it mut be of length 1 or 2. Got ", *opt_dim);
//   } else {
//     TORCH_CHECK(X.dim() == 1 || X.dim() == 2, "linalg.norm: If ",
//                 "dim is not specified but ord is, the input must be 1D or 2D. Got ", X.dim(), "D.");
//   }
//   using Int = at::IntArrayRef::value_type;
//   auto dim = opt_dim.has_value() ? opt_dim.value().vec() : std::vector<Int>{0, 1};
//   return NPUNativeFunctions::linalg_matrix_norm(X, ord, dim, keepdim, opt_dtype);
// }

}
}