// Copyright (c) 2023 Huawei Technologies Co., Ltd
// All rights reserved.
//
// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"

namespace at_npu {
namespace native {
typedef enum {
    FOREACH_ADD = 0,
    FOREACH_MUL,
    FOREACH_DIV,
    FOREACH_SQRT,
    FOREACH_ADDCMUL,
    FOREACH_ADDCDIV
} FOREACH_OP_TYPE;

bool can_use_fast_route(c10::ArrayRef<at::TensorList> tensorLists,
                        c10::ArrayRef<at::Scalar> scalarList = {}) {
  return false;
}

bool can_use_fast_route(at::TensorList tensors1, at::TensorList tensors2) {
  return can_use_fast_route({tensors1, tensors2}, {});
}

void foreach_dispatch_list_op_(c10::ArrayRef<at::TensorList> tensorLists,
                               c10::ArrayRef<at::Scalar> scalarList = {},
                               FOREACH_OP_TYPE type = FOREACH_ADD)
{
  return;
}

std::vector<at::Tensor> foreach_dispatch_list_op(c10::ArrayRef<at::TensorList> tensorLists,
                                              c10::ArrayRef<at::Scalar> scalarList = {},
                                              FOREACH_OP_TYPE type = FOREACH_ADD)
{
  std::vector<at::Tensor> vec_res;
  return vec_res;
}

#define FOREACH_BINARY_OP_LIST_ALPHA_NPU(FUNCTION, NAME, OP)                                                          \
std::vector<at::Tensor> NPUNativeFunctions::_foreach_##NAME(at::TensorList tensors1,                                  \
    at::TensorList tensors2, const at::Scalar& alpha) {                                                               \
  if (!can_use_fast_route({tensors1, tensors2}, alpha)) {                                                             \
    return at::native::foreach_tensor_##NAME##_list_kernel_slow(tensors1, tensors2, alpha);                           \
  }                                                                                                                   \
  return FUNCTION({tensors1, tensors2}, alpha, OP);                                                                   \
}                                                                                                                     \
                                                                                                                      \
void NPUNativeFunctions::_foreach_##NAME##_(at::TensorList tensors1,                                                  \
                                            at::TensorList tensors2, const at::Scalar& alpha) {                       \
  if (!can_use_fast_route(tensors1, tensors2)) {                                                                      \
    at::native::foreach_tensor_##NAME##_list_kernel_slow_(tensors1, tensors2, alpha);                                 \
  }                                                                                                                   \
  FUNCTION##_({tensors1, tensors2}, alpha, OP);                                                                       \
}

#define FOREACH_BINARY_OP_SCALAR_NPU(FUNCTION, NAME, OP)                                                            \
void NPUNativeFunctions::_foreach_##NAME##_(at::TensorList tensors, const at::Scalar& scalar) {                     \
  if (!can_use_fast_route(tensors, scalar)) {                                                                       \
    at::native::foreach_tensor_##NAME##_scalar_kernel_slow_(tensors, scalar);                                       \
  }                                                                                                                 \
  FUNCTION##_(tensors, scalar, OP);                                                                                 \
}                                                                                                                   \
                                                                                                                    \
std::vector<at::Tensor> NPUNativeFunctions::_foreach_##NAME(at::TensorList tensors, const at::Scalar& scalar) {     \
  if (!can_use_fast_route(tensors, scalar)) {                                                                       \
    return at::native::foreach_tensor_##NAME##_scalar_kernel_slow(tensors, scalar);                                 \
  }                                                                                                                 \
                                                                                                                    \
  return FUNCTION(tensors, scalar, OP);                                                                             \
} 

#define FOREACH_BINARY_OP_SCALARLIST_NPU(FUNCTION, NAME, OP)                                                          \
void NPUNativeFunctions::_foreach_##NAME##_(at::TensorList tensors, at::ArrayRef<at::Scalar> scalars) {               \
  if (!can_use_fast_route({tensors}, scalars)) {                                                                      \
    at::native::foreach_tensor_##NAME##_scalarlist_kernel_slow_(tensors, scalars);                                    \
  }                                                                                                                   \
  FUNCTION##_({tensors}, scalars, OP);                                                                                \
}                                                                                                                     \
                                                                                                                      \
std::vector<at::Tensor> NPUNativeFunctions::_foreach_##NAME(at::TensorList tensors,                                   \
                                                            at::ArrayRef<at::Scalar> scalars) {                       \
  if (!can_use_fast_route({tensors}, scalars)) {                                                                      \
    return at::native::foreach_tensor_##NAME##_scalarlist_kernel_slow(tensors, scalars);                              \
  }                                                                                                                   \
  return FUNCTION({tensors}, scalars);                                                                                \
}

#define FOREACH_BINARY_OP_LIST_NPU(FUNCTION, NAME, OP)                                                                \
std::vector<at::Tensor> NPUNativeFunctions::_foreach_##NAME(at::TensorList tensors1, at::TensorList tensors2) {       \
  if (!can_use_fast_route({tensors1, tensors2})) {                                                                    \
    return at::native::foreach_tensor_##NAME##_list_kernel_slow(tensors1, tensors2);                                  \
  }                                                                                                                   \
  return FUNCTION({tensors1, tensors2}, {}, OP);                                                                      \
}                                                                                                                     \
                                                                                                                      \
void NPUNativeFunctions::_foreach_##NAME##_(at::TensorList tensors1, at::TensorList tensors2) {                       \
  if (!can_use_fast_route({tensors1, tensors2})) {                                                                    \
    at::native::foreach_tensor_##NAME##_list_kernel_slow_(tensors1, tensors2);                                        \
  }                                                                                                                   \
  FUNCTION##_({tensors1, tensors2}, {}, OP);                                                                          \
}

#define FOREACH_UNARY_OP_NPU(FUNCTION, NAME, OP)                                                                      \
std::vector<at::Tensor> NPUNativeFunctions::_foreach_##NAME(at::TensorList tensors) {                                 \
  if (!can_use_fast_route(tensors)) {                                                                                 \
    return at::native::foreach_tensor_##NAME##_slow(tensors);                                                         \
  }                                                                                                                   \
  return FUNCTION(tensors, {}, OP);                                                                                   \
}                                                                                                                     \
                                                                                                                      \
void NPUNativeFunctions::_foreach_##NAME##_(at::TensorList tensors) {                                                 \
  if (!can_use_fast_route(tensors)) {                                                                                 \
    at::native::foreach_tensor_##NAME##_slow_(tensors);                                                               \
  }                                                                                                                   \
  FUNCTION##_(tensors, {}, OP);                                                                                       \
}

#define FOREACH_POINTWISE_OP_SCALAR_NPU(FUNCTION, NAME, OP)                                                           \
std::vector<at::Tensor> NPUNativeFunctions::_foreach_##NAME(at::TensorList input, at::TensorList tensors1,            \
    at::TensorList tensors2, const at::Scalar& scalar) {                                                              \
  if (!can_use_fast_route({input, tensors1, tensors2}, scalar)) {                                                     \
    return at::native::foreach_tensor_##NAME##_scalar_slow(input, tensors1, tensors2, scalar);                        \
  }                                                                                                                   \
  return FUNCTION({input, tensors1, tensors2}, scalar, OP);                                                           \
}                                                                                                                     \
                                                                                                                      \
void NPUNativeFunctions::_foreach_##NAME##_(at::TensorList input, at::TensorList tensors1,                            \
    at::TensorList tensors2, const at::Scalar& scalar) {                                                              \
  if (!can_use_fast_route({input, tensors1, tensors2}, scalar)) {                                                     \
    at::native::foreach_tensor_##NAME##_scalar_slow_(input, tensors1, tensors2, scalar);                              \
  }                                                                                                                   \
  FUNCTION##_({input, tensors1, tensors2}, scalar, OP);                                                               \
}

#define FOREACH_POINTWISE_OP_SCALARLIST_NPU(FUNCTION, NAME, OP)                                                       \
std::vector<at::Tensor> NPUNativeFunctions::_foreach_##NAME(at::TensorList input, at::TensorList tensors1,            \
    at::TensorList tensors2, at::ArrayRef<at::Scalar> scalars) {                                                      \
  if (!can_use_fast_route({input, tensors1, tensors2}, scalars)) {                                                    \
    return at::native::foreach_tensor_##NAME##_scalarlist_slow(input, tensors1, tensors2, scalars);                   \
  }                                                                                                                   \
  return FUNCTION({input, tensors1, tensors2}, scalars, OP);                                                          \
}                                                                                                                     \
                                                                                                                      \
void NPUNativeFunctions::_foreach_##NAME##_(at::TensorList input, at::TensorList tensors1,                            \
    at::TensorList tensors2, at::ArrayRef<at::Scalar> scalars) {                                                      \
  if (!can_use_fast_route({input, tensors1, tensors2}, scalars)) {                                                    \
    at::native::foreach_tensor_##NAME##_scalarlist_slow_(input, tensors1, tensors2, scalars);                         \
  }                                                                                                                   \
  FUNCTION##_({input, tensors1, tensors2}, scalars, OP);                                                              \
}

FOREACH_BINARY_OP_LIST_ALPHA_NPU(foreach_dispatch_list_op, add, FOREACH_ADD);

FOREACH_BINARY_OP_SCALAR_NPU(foreach_dispatch_list_op, add, FOREACH_ADD);
FOREACH_BINARY_OP_SCALAR_NPU(foreach_dispatch_list_op, div, FOREACH_DIV);
FOREACH_BINARY_OP_SCALAR_NPU(foreach_dispatch_list_op, mul, FOREACH_MUL);

FOREACH_BINARY_OP_SCALARLIST_NPU(foreach_dispatch_list_op, add, FOREACH_ADD);
FOREACH_BINARY_OP_SCALARLIST_NPU(foreach_dispatch_list_op, mul, FOREACH_MUL);
FOREACH_BINARY_OP_SCALARLIST_NPU(foreach_dispatch_list_op, div, FOREACH_DIV);

FOREACH_BINARY_OP_LIST_NPU(foreach_dispatch_list_op, mul, FOREACH_MUL);
FOREACH_BINARY_OP_LIST_NPU(foreach_dispatch_list_op, div, FOREACH_DIV);

FOREACH_UNARY_OP_NPU(foreach_dispatch_list_op, sqrt, FOREACH_SQRT);

FOREACH_POINTWISE_OP_SCALAR_NPU(foreach_dispatch_list_op, addcdiv, FOREACH_ADDCDIV);
FOREACH_POINTWISE_OP_SCALAR_NPU(foreach_dispatch_list_op, addcmul, FOREACH_ADDCMUL);

FOREACH_POINTWISE_OP_SCALARLIST_NPU(foreach_dispatch_list_op, addcdiv, FOREACH_ADDCDIV);
FOREACH_POINTWISE_OP_SCALARLIST_NPU(foreach_dispatch_list_op, addcmul, FOREACH_ADDCMUL);
} // namespace at_npu
} // namespace at_npu
