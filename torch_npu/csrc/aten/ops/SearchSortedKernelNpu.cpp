#include "torch_npu/csrc/framework/utils/OpAdapter.h"

namespace at_npu {
namespace native {

//Tensor
at::Tensor& search_sorted_out_npu_nocheck(const at::Tensor& sorted_sequence, 
                                          const at::Tensor& self,
                                          c10::optional<bool> right,
                                          at::Tensor& result) {
  OpCommand cmd;
  cmd.Name("SearchSorted")
      .Input(sorted_sequence)
      .Input(self)
      .Output(result);
  if (right != c10::nullopt) {
    cmd.Attr("right", bool(right));
  }
  cmd.Run();

  return result;
}

//Tensor
at::Tensor search_sorted_tensor(const at::Tensor& sorted_sequence, const at::Tensor& self, c10::optional<c10::ScalarType> dtype, c10::optional<bool> right) {
  at::Tensor result = OpPreparation::ApplyTensor(self);
  result = search_sorted_out_npu_nocheck(sorted_sequence, self, right, result);
  if (dtype.has_value()) {
    return result.toType(dtype.value());
  }
  else {
    return result;
  }
}

//Tensor_out
at::Tensor& search_sorted_tensor_out(const at::Tensor& sorted_sequence, const at::Tensor& self, c10::optional<c10::ScalarType> dtype, c10::optional<bool> right, at::Tensor& result) {
  OpPreparation::CheckOut(
    {self},
    result,
    self);
  search_sorted_out_npu_nocheck(sorted_sequence, self, right, result);

  return result;
}

//Scalar
at::Tensor& search_sorted_out_npu_nocheck(const at::Tensor& sorted_sequence, 
                                                 const at::Scalar& self,
                                                 c10::optional<bool> right,
                                                 at::Tensor& result) {
  OpCommand cmd;
  cmd.Name("SearchSorted")
      .Input(sorted_sequence)
      .Input(self, sorted_sequence.scalar_type())
      .Output(result);
  if (right != c10::nullopt) {
    cmd.Attr("right", bool(right));
  }
  cmd.Run();

  return result;
}

//Scalar
at::Tensor search_sorted_scalar(const at::Tensor& sorted_sequence, const at::Scalar& self, c10::optional<c10::ScalarType> dtype, c10::optional<bool> right) {
  at::Tensor result;
  result = search_sorted_out_npu_nocheck(sorted_sequence, self, right, result);
  if (dtype.has_value()) {
    return result.toType(dtype.value());
  }
  else {
    return result;
  }
}



} // namespace native
} // namespace at_npu