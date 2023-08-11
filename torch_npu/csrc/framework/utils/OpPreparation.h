// Copyright (c) 2020 Huawei Technologies Co., Ltd
// All rights reserved.
//
// Licensed under the BSD 3-Clause License  (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at_npu
//
// https://opensource.org/licenses/BSD-3-Clause
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#ifndef __PULGIN_NATIVE_NPU_UTILS_OP_PREPARATION__
#define __PULGIN_NATIVE_NPU_UTILS_OP_PREPARATION__

#include "torch_npu/csrc/framework/utils/NPUDefinition.h"
#include "torch_npu/csrc/framework/OpCommand.h"

namespace at_npu {
namespace native {

class OpPreparation {
public:
  static UnifiedResult binary_op_check(at::Tensor &out, const at::Tensor &a, const at::Tensor &b,
                                       bool check_mem_overlap);
  static UnifiedResult binary_op_check(at::Tensor &out, const at::Tensor &a, const c10::Scalar b,
                                       bool check_mem_overlap);
  static UnifiedResult comparison_op_check(at::Tensor &out, const at::Tensor &a, const at::Tensor &b,
                                           bool check_mem_overlap);
  static UnifiedResult unary_op_check(at::Tensor &out, const at::Tensor &a, bool check_mem_overlap);
  static void nullary_op(at::Tensor &out);
  static UnifiedResult reduce_op_check(at::Tensor &out, const at::Tensor &a);
  static UnifiedResult reduce_op_check(at::Tensor &out1, at::Tensor &out2, const at::Tensor &a);

  // From CalcuOpUtil part
  static aclDataType convert_to_acl_data_type(const at::ScalarType &data_type);
  static aclDataType convert_to_acl_data_type(const at::ScalarType &data_type,
                                              const string &realDataType);
  static at::Tensor copy_scalar_to_device(const c10::Scalar &cpu_scalar,
                                          at::ScalarType scalar_data_type);
  static at::Tensor copy_tensor_host_to_device(const at::Tensor &cpu_tensor);
  static NPUStatus aclrt_memcpy_async(const std::pair<at::Tensor, int64_t> &dst,
                                      size_t dst_size,
                                      const std::pair<at::Tensor, int64_t> &src,
                                      size_t src_size, aclrtMemcpyKind kind);

  static void check_memory_over_laps(c10::ArrayRef<at::Tensor> inputs,
                                     c10::ArrayRef<at::Tensor> outputs);
  static int64_t make_wrap_dim(int64_t dim, int64_t dim_post_expr);
  static bool is_transpose_last_two_dims(const at::Tensor &tensor);
  static bool is_mm_transpose(const at::Tensor &tensor);
  static bool is_scalar_wrapped_to_tensor(const at::Tensor &tensor);
  static bool is_nd_to_nz_on_the_fly(const at::Tensor &self, const at::Tensor &mat2);
  static bool is_transpose_inner_axis(const at::Tensor &self);
  static bool is_transpose_both_inner_axis(const at::Tensor &self, const at::Tensor &mat2);
  static bool is_scalar_one(const c10::Scalar &scalar);
  static float get_scalar_float_value(const c10::Scalar &scalar);
  static int64_t get_tensor_npu_format(const at::Tensor &tensor);
  static string get_reduction_str(int64_t reduction);
  static c10::SmallVector<at::Tensor, N>
  convert_tensor_list_to_small_vector(at::TensorList tensors);
  static c10::SmallVector<int64_t, N>
  convert_int_array_ref_to_small_vector(c10::IntArrayRef intArray);
  static c10::SmallVector<int64_t, N>
  get_dimlist_for_tensor(const at::Tensor &self);
  static int64_t complete_pad(int64_t s_size, int64_t p_size, int64_t k_size,
                              int64_t stride);
  static c10::SmallVector<int64_t, 3>
  compute_output_size(c10::IntArrayRef input_size,
                      at::OptionalIntArrayRef output_size,
                      c10::optional<c10::ArrayRef<double>> scale_factors);
  static c10::optional<double>
  get_scale_value(c10::optional<c10::ArrayRef<double>> scales, int idx);

  // DEPRECATED: CheckOut will be deprecated, please use check_tensor to check output tensor instead.
  static void CheckOut(const std::initializer_list<at::Tensor> &inputs, at::Tensor &output, at::Tensor dst);
  static void CheckOut(const std::initializer_list<at::Tensor> &inputs, at::Tensor &output, at::Tensor dst,
                       c10::IntArrayRef shape);
  static void CheckOut(const std::initializer_list<at::Tensor> &input, at::Tensor &output, int64_t format,
                       at::ScalarType dtype, c10::IntArrayRef shape);
  // DEPRECATED: CastBackToOriFormat will be deprecated, please use cast_to_ori_format instead.
  static at::Tensor CastBackToOriFormat(const at::Tensor &tensor);
  static at::Tensor &CastBackToOriFormat(at::Tensor &tensor);
  // DEPRECATED: ApplyTensor will be deprecated, please use apply_tensor instead.
  static at::Tensor ApplyTensor(const at::Tensor &src);
  static at::Tensor ApplyTensor(const at::Tensor &src, c10::IntArrayRef sizes);
  static at::Tensor ApplyTensor(const at::Tensor &src, const c10::TensorOptions &options);
  static at::Tensor ApplyTensor(c10::IntArrayRef sizes, const c10::TensorOptions &options, const at::Tensor &src);
  // DEPRECATED: ApplyTensorWithFormat will be deprecated, please use apply_tensor_with_format instead.
  static at::Tensor ApplyTensorWithFormat(const at::Tensor &src, int64_t format, bool keep_format = false);
  static at::Tensor ApplyTensorWithFormat(const at::Tensor &src, c10::IntArrayRef sizes, int64_t format,
                                          bool keep_format = false);
  static at::Tensor ApplyTensorWithFormat(c10::IntArrayRef sizes, const c10::TensorOptions &options, int64_t format,
                                          bool keep_format = false);
  // DEPRECATED: ApplyTensorWithSizes will be deprecated, please use apply_tensor_with_sizes instead.
  static at::Tensor ApplyTensorWithSizes(c10::IntArrayRef sizes, const c10::TensorOptions &options);
  // DEPRECATED: CheckMemory will be deprecated, please use check_memory instead.
  static void CheckMemory(const std::initializer_list<at::Tensor> &inputs,
                          const std::initializer_list<at::Tensor> &outputs);
  // DEPRECATED: IsCPUScalar will be deprecated, please use is_cpu_scalar instead.
  static bool IsCPUScalar(const at::Tensor &tensor);

  // check output tensor
  static void check_tensor(const std::initializer_list<at::Tensor> &src_list, at::Tensor &dst,
                           at::ScalarType expect_dtype, c10::IntArrayRef expect_size);
  static void check_tensor(const std::initializer_list<at::Tensor> &src_list, at::Tensor &dst,
                           const at::Tensor &expect_tensor);
  static void check_tensor(const std::initializer_list<at::Tensor> &src_list, at::Tensor &dst,
                           c10::IntArrayRef expect_size);
  static void check_tensor(const std::initializer_list<at::Tensor> &src_list, at::Tensor &dst,
                           const at::Tensor &expect_tensor, c10::IntArrayRef expect_size);
  // check memory overlaps
  static void check_memory(const std::initializer_list<at::Tensor> &inputs,
                           const std::initializer_list<at::Tensor> &outputs);
  // cast format
  static at::Tensor cast_to_ori_format(const at::Tensor &tensor);
  static at::Tensor &cast_to_ori_format(at::Tensor &tensor);
  // used to apply output tensor
  static at::Tensor apply_tensor(const at::Tensor &src);
  static at::Tensor apply_tensor(const at::Tensor &src, c10::IntArrayRef sizes);
  static at::Tensor apply_tensor(const at::Tensor &src, const c10::TensorOptions &options);
  static at::Tensor apply_tensor(c10::IntArrayRef sizes, const c10::TensorOptions &options, const at::Tensor &src);
  static at::Tensor apply_tensor_with_format(const at::Tensor &src, int64_t format, bool keep_format = false);
  static at::Tensor apply_tensor_with_format(const at::Tensor &src, c10::IntArrayRef sizes, int64_t format,
                                             bool keep_format = false);
  static at::Tensor apply_tensor_with_format(c10::IntArrayRef sizes, const c10::TensorOptions &options, int64_t format,
                                             bool keep_format = false);
  static at::Tensor apply_tensor_with_sizes(c10::IntArrayRef sizes, const c10::TensorOptions &options);
  // used to check cpu scalar
  static bool is_cpu_scalar(const at::Tensor &tensor);
};
}  // namespace native
}  // namespace at_npu

#endif
