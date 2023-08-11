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

#include "torch_npu/csrc/aten/mirror/NPUMemoryOverlap.h"
#include "torch_npu/csrc/framework/utils/OpPreparation.h"
#include "torch_npu/csrc/framework/FormatHelper.h"
#include "torch_npu/csrc/framework/InferFormat.h"
#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/framework/graph/util/GraphModeGuard.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/core/npu/DeviceUtils.h"
#include "torch_npu/csrc/core/NPUBridge.h"
#include "torch_npu/csrc/core/NPUStorageImpl.h"
#include "torch_npu/csrc/core/npu/NpuVariables.h"

namespace {
constexpr float EPSILON = 1e-6;

// check all at::ScalarType is not negative
#define ENUM_PAIR_FUNC(_1, n)                                                  \
  static_assert(static_cast<int64_t>(at::ScalarType::n) >= 0,                  \
                #n " is negative");
AT_FORALL_SCALAR_TYPES_WITH_COMPLEX_AND_QINTS(ENUM_PAIR_FUNC)
#undef ENUM_PAIR_FUNC

#define AT_ALL_SCALAR_TYPE_AND_ACL_DATATYPE_PAIR(_)                            \
  _(at::ScalarType::Byte, ACL_UINT8)                                           \
  _(at::ScalarType::Char, ACL_INT8)                                            \
  _(at::ScalarType::Short, ACL_INT16)                                          \
  _(at::ScalarType::Int, ACL_INT32)                                            \
  _(at::ScalarType::Long, ACL_INT64)                                           \
  _(at::ScalarType::Half, ACL_FLOAT16)                                         \
  _(at::ScalarType::Float, ACL_FLOAT)                                          \
  _(at::ScalarType::Double, ACL_DOUBLE)                                        \
  _(at::ScalarType::ComplexHalf, ACL_DT_UNDEFINED)                             \
  _(at::ScalarType::ComplexFloat, ACL_COMPLEX64)                               \
  _(at::ScalarType::ComplexDouble, ACL_COMPLEX128)                             \
  _(at::ScalarType::Bool, ACL_BOOL)                                            \
  _(at::ScalarType::QInt8, ACL_DT_UNDEFINED)                                   \
  _(at::ScalarType::QUInt8, ACL_DT_UNDEFINED)                                  \
  _(at::ScalarType::QInt32, ACL_DT_UNDEFINED)                                  \
  _(at::ScalarType::BFloat16, ACL_BF16)                                        \
  _(at::ScalarType::QUInt4x2, ACL_DT_UNDEFINED)                                \
  _(at::ScalarType::QUInt2x4, ACL_DT_UNDEFINED)                                \
  _(at::ScalarType::Undefined, ACL_DT_UNDEFINED)                               \
  _(at::ScalarType::NumOptions, ACL_DT_UNDEFINED)

constexpr aclDataType kATenScalarTypeToAclDataTypeTable
    [static_cast<int64_t>(at::ScalarType::NumOptions) + 1] = {
#define DEFINE_ENUM(_1, n) n,
        AT_ALL_SCALAR_TYPE_AND_ACL_DATATYPE_PAIR(DEFINE_ENUM)
#undef DEFINE_ENUM
};

// check at::ScalarType has been changed or not
#define ENUM_PAIR_FUNC(at_dtype, acl_dtype)                                    \
  static_assert(                                                               \
      kATenScalarTypeToAclDataTypeTable[static_cast<int64_t>(at_dtype)] ==     \
          (acl_dtype),                                                         \
      #at_dtype " and " #acl_dtype " is not match any more, please check "       \
                "AT_ALL_SCALAR_TYPE_AND_ACL_DATATYPE_PAIR and modify it");
AT_ALL_SCALAR_TYPE_AND_ACL_DATATYPE_PAIR(ENUM_PAIR_FUNC)
#undef DEFINE_ENUM

static std::unordered_map<aclDataType, at::ScalarType>
    ACL_SCALAR_TYPE_TO_AT_TYPE_MAP = {
        {ACL_UINT8, at::ScalarType::Byte},
        {ACL_INT8, at::ScalarType::Char},
        {ACL_INT16, at::ScalarType::Short},
        {ACL_INT32, at::ScalarType::Int},
        {ACL_FLOAT16, at::ScalarType::Half},
        {ACL_FLOAT, at::ScalarType::Float},
        {ACL_BOOL, at::ScalarType::Bool},
        {ACL_INT64, at::ScalarType::Long},
        {ACL_DOUBLE, at::ScalarType::Double},
};

static std::map<const string, const aclDataType>
    STRING_SCALAR_TYPE_TO_ACL_TYPE_MAP = {{"uint16", ACL_UINT16},
                                          {"uint8", ACL_UINT8},
                                          {"uint64", ACL_UINT64},
                                          {"string", ACL_STRING}};
} // namespace

namespace at_npu
{
  namespace native
  {

    UnifiedResult OpPreparation::binary_op_check(
        at::Tensor &out,
        const at::Tensor &a,
        const at::Tensor &b,
        bool check_mem_overlap)
    {
      UnifiedResult unified_result;
      if (a.dtype() != b.dtype())
      {
        std::tuple<at::ScalarType, c10::IntArrayRef> binary_op = NPUTensorIterator::binary_op(out, a, b, check_mem_overlap);
        unified_result.common_type = std::get<0>(binary_op);
        unified_result.common_shape = std::get<1>(binary_op);
      }
      return unified_result;
    }

    UnifiedResult OpPreparation::binary_op_check(
        at::Tensor &out,
        const at::Tensor &a,
        const c10::Scalar b,
        bool check_mem_overlap)
    {
      UnifiedResult unified_result;
      std::tuple<at::ScalarType, c10::IntArrayRef> binary_op = NPUTensorIterator::binary_op(a, b);
      unified_result.common_type = std::get<0>(binary_op);
      unified_result.common_shape = std::get<1>(binary_op);
      return unified_result;
    }

    UnifiedResult OpPreparation::comparison_op_check(
        at::Tensor &out,
        const at::Tensor &a,
        const at::Tensor &b,
        bool check_mem_overlap)
    {
      UnifiedResult unified_result;
      if (a.dtype() != b.dtype())
      {
        std::tuple<at::ScalarType, c10::IntArrayRef> comparison_op = NPUTensorIterator::comparison_op(out, a, b, check_mem_overlap);
        unified_result.common_type = std::get<0>(comparison_op);
        unified_result.common_shape = std::get<1>(comparison_op);
      }
      if (out.dtype() != a.dtype() && out.dtype() != b.dtype())
      {
        unified_result.result_type_defined = true;
      }
      return unified_result;
    }

    UnifiedResult OpPreparation::unary_op_check(
        at::Tensor &out,
        const at::Tensor &a,
        bool check_mem_overlap)
    {
      UnifiedResult unified_result;
      std::tuple<at::ScalarType, c10::IntArrayRef> unary_op = NPUTensorIterator::unary_op(out, a, check_mem_overlap);
      unified_result.common_type = std::get<0>(unary_op);
      unified_result.common_shape = std::get<1>(unary_op);
      return unified_result;
    }

    void OpPreparation::nullary_op(at::Tensor &out)
    {
      NPUTensorIterator::nullary_op(out);
    }

    UnifiedResult OpPreparation::reduce_op_check(at::Tensor &out, const at::Tensor &a)
    {
      UnifiedResult unified_result;
      std::tuple<at::ScalarType, c10::IntArrayRef> reduce_op = NPUTensorIterator::reduce_op(out, a);
      unified_result.common_type = std::get<0>(reduce_op);
      unified_result.common_shape = std::get<1>(reduce_op);
      return unified_result;
    }

    UnifiedResult OpPreparation::reduce_op_check(at::Tensor &out1, at::Tensor &out2, const at::Tensor &a)
    {
      UnifiedResult unified_result;
      std::tuple<at::ScalarType, c10::IntArrayRef> reduce_op = NPUTensorIterator::reduce_op(out1, out2, a);
      unified_result.common_type = std::get<0>(reduce_op);
      unified_result.common_shape = std::get<1>(reduce_op);
      return unified_result;
    }

    // From CalcuOpUtil part
    aclDataType OpPreparation::convert_to_acl_data_type(const at::ScalarType &data_type) {
      auto acl_dtype =
          kATenScalarTypeToAclDataTypeTable[static_cast<int64_t>(data_type)];
      TORCH_CHECK(acl_dtype != ACL_DT_UNDEFINED,
                  std::string(c10::toString(data_type)) + " has not been supported")
      return acl_dtype;
    }

    aclDataType OpPreparation::convert_to_acl_data_type(
        const at::ScalarType &data_type,
        const string &realDataType) {
      auto acl_dtype = kATenScalarTypeToAclDataTypeTable[static_cast<int64_t>(data_type)];
      TORCH_CHECK(acl_dtype != ACL_DT_UNDEFINED,
                  std::string(c10::toString(data_type)) + " has not been supported")
      if (!realDataType.empty()) {
        return STRING_SCALAR_TYPE_TO_ACL_TYPE_MAP[realDataType];
      }
      return acl_dtype;
    }

    at::Tensor OpPreparation::copy_scalar_to_device(const c10::Scalar &cpu_scalar,
                                                    at::ScalarType scalar_data_type) {
      return OpPreparation::copy_tensor_host_to_device(
          scalar_to_tensor(cpu_scalar).to(scalar_data_type));
    }

    at::Tensor OpPreparation::copy_tensor_host_to_device(const at::Tensor &cpu_tensor) {
      at::Tensor cpuPinMemTensor = cpu_tensor.pin_memory();
      int deviceIndex = 0;
      NPU_CHECK_ERROR(aclrtGetDevice(&deviceIndex));
      return cpuPinMemTensor.to(
          c10::Device(torch_npu::utils::get_npu_device_type(), deviceIndex),
          cpuPinMemTensor.scalar_type(), true, true);
    }

    NPUStatus OpPreparation::aclrt_memcpy_async(
        const std::pair<at::Tensor, int64_t> &dst,
        size_t dst_size,
        const std::pair<at::Tensor, int64_t> &src,
        size_t src_size, aclrtMemcpyKind kind) {
      GraphModeGuard mode_guard(c10_npu::ModeKind::SINGLE_OP_MODE);
      void *dst_ptr = reinterpret_cast<uint8_t *>(dst.first.data_ptr()) +
                      dst.second * dst.first.itemsize();
      void *src_ptr = reinterpret_cast<uint8_t *>(src.first.data_ptr()) +
                      src.second * src.first.itemsize();
      NPU_CHECK_ERROR(c10_npu::queue::LaunchAsyncCopyTask(
          dst_ptr, dst_size, const_cast<void *>(src_ptr), src_size, kind));

      return "SUCCESS";
    }

    void OpPreparation::check_memory_over_laps(
        c10::ArrayRef<at::Tensor> inputs,
        c10::ArrayRef<at::Tensor> outputs) {
      for (int i = 0; i < outputs.size(); i++) {
        if (!outputs[i].defined())
          continue;

        assert_no_internal_overlap(outputs[i]);

        for (int j = 0; j < inputs.size(); j++) {
          assert_no_partial_overlap(outputs[i], inputs[j]);
        }
      }
    }

    int64_t OpPreparation::make_wrap_dim(int64_t dim, int64_t dim_post_expr) {
      if (dim_post_expr <= 0) {
        dim_post_expr = 1; // this will make range [-1, 0]
      }
      if (dim < 0) {
        dim += dim_post_expr;
      }
      return dim;
    }

    bool OpPreparation::is_transpose_last_two_dims(const at::Tensor &tensor) {
      if (tensor.dim() < 2 || tensor.dim() > 3) {
        return false;
      }
      int64_t numel = 1;
      auto storageSize = torch_npu::NPUBridge::GetNpuStorageImpl(tensor)
                            ->get_npu_desc()
                            .storage_sizes_;

      for (int i = 0; i < storageSize.size(); i++) {
        numel *= storageSize[i];
      }

      int64_t dim1 = tensor.dim() - 1;
      int64_t dim2 = tensor.dim() - 2;

      auto tensor_desc =
          torch_npu::NPUBridge::GetNpuStorageImpl(tensor)->get_npu_desc();
      if (tensor.stride(dim2) == 1 && tensor.stride(dim1) == tensor.size(dim2) &&
          tensor.size(dim1) == tensor_desc.base_sizes_[dim2] &&
          tensor.size(dim2) == tensor_desc.base_sizes_[dim1] &&
          tensor.numel() == numel &&
          tensor_desc.base_sizes_.size() == tensor.dim()) {
        return true;
      } else {
        return false;
      }
    }

    bool OpPreparation::is_mm_transpose(const at::Tensor &tensor) {
      if (tensor.dim() < 2 || tensor.dim() > 3) {
        return false;
      }
      int64_t dim1 = tensor.dim() - 1;
      int64_t dim2 = tensor.dim() - 2;

      if (tensor.stride(dim2) == 1 && tensor.stride(dim1) == tensor.size(dim2)) {
        return true;
      } else {
        return false;
      }
    }

    bool OpPreparation::is_scalar_wrapped_to_tensor(const at::Tensor &tensor) {
      return tensor.unsafeGetTensorImpl()->is_wrapped_number() &&
            (!torch_npu::utils::is_npu(tensor));
    }

    bool OpPreparation::is_nd_to_nz_on_the_fly(const at::Tensor &self, const at::Tensor &mat2) {
      const static int64_t kInnerAxisMinLimit = 128;
      const static int64_t kInnerAxisMaxLimit = 65535;
      if (self.dim() < 2 || mat2.dim() < 2) {
        return false;
      }
      // get inner axis of input after transpose.
      int64_t self_inner_axis = self.size(self.dim() - 1);
      int64_t self_outer_axis = self.size(self.dim() - 2);
      int64_t mat2_inner_axis = mat2.size(mat2.dim() - 1);
      int64_t mat2_outer_axis = mat2.size(mat2.dim() - 2);
      if (is_transpose_last_two_dims(self)) {
        self_inner_axis = self.size(self.dim() - 2);
        self_outer_axis = self.size(self.dim() - 1);
      }
      if (is_transpose_last_two_dims(mat2)) {
        mat2_inner_axis = mat2.size(mat2.dim() - 2);
        mat2_outer_axis = mat2.size(mat2.dim() - 1);
      }
      if (self_inner_axis * self_outer_axis <= kInnerAxisMaxLimit &&
          mat2_inner_axis * mat2_outer_axis <= kInnerAxisMaxLimit) {
        // too small tensor size
        return true;
      }
      // self inner_axis and mat2_inner_axis both in [128, 65535] or in (0, 128) and is multi of 16
      return ((self_inner_axis >= kInnerAxisMinLimit && self_inner_axis <= kInnerAxisMaxLimit) ||
              (self_inner_axis < kInnerAxisMinLimit && !(self_inner_axis & 0xF))) &&
             ((mat2_inner_axis >= kInnerAxisMinLimit && mat2_inner_axis <= kInnerAxisMaxLimit) ||
              (mat2_inner_axis < kInnerAxisMinLimit && !(mat2_inner_axis & 0xF)));
    }

    bool OpPreparation::is_transpose_inner_axis(const at::Tensor &self) {
      const static int64_t kInnerAxisMinBytes = 256;
      const static int64_t kInnerAxisMaxLimit = 65535;
      if (c10_npu::GetSocVersion() < c10_npu::SocVersion::Ascend910B1 || self.dim() < 2 ||
          (self.scalar_type() != at::ScalarType::Half && self.scalar_type() != at::ScalarType::Float)) {
        return false;
      }
      int64_t data_type = elementSize(self.scalar_type());
      int64_t self_inner_axis = self.size(self.dim() - 1);
      int64_t self_outer_axis = self.size(self.dim() - 2);
      if (is_mm_transpose(self)) {
        self_inner_axis = self.size(self.dim() - 2);
        self_outer_axis = self.size(self.dim() - 1);
      }
      if (self_inner_axis == 1 && self_outer_axis > kInnerAxisMaxLimit) {
        return true;
      }
      if (self_inner_axis * self_outer_axis <= kInnerAxisMaxLimit) {
        // too small tensor size
        return false;
      }
      return ((self_inner_axis > kInnerAxisMaxLimit) ||
              (self_inner_axis * data_type < kInnerAxisMinBytes && bool((self_inner_axis * data_type) & 0x1F))) &&
             ((self_outer_axis * data_type >= kInnerAxisMinBytes && self_outer_axis <= kInnerAxisMaxLimit) ||
              (self_outer_axis * data_type < kInnerAxisMinBytes && !((self_outer_axis * data_type) & 0x1F)));
    }

    bool OpPreparation::is_transpose_both_inner_axis(const at::Tensor &self, const at::Tensor &mat2) {
      const static int64_t kInnerAxisMaxLimit = 65535;
      int64_t self_inner_axis = self.size(self.dim() - 1);
      int64_t self_outer_axis = self.size(self.dim() - 2);
      int64_t mat2_inner_axis = mat2.size(mat2.dim() - 1);
      int64_t mat2_outer_axis = mat2.size(mat2.dim() - 2);
      if (is_transpose_last_two_dims(self)) {
        self_inner_axis = self.size(self.dim() - 2);
        self_outer_axis = self.size(self.dim() - 1);
      }
      if (is_transpose_last_two_dims(mat2)) {
        mat2_inner_axis = mat2.size(mat2.dim() - 2);
        mat2_outer_axis = mat2.size(mat2.dim() - 1);
      }
      return self_inner_axis > kInnerAxisMaxLimit && self_outer_axis <= kInnerAxisMaxLimit &&
             mat2_inner_axis > kInnerAxisMaxLimit && mat2_outer_axis <= kInnerAxisMaxLimit;
    }

    bool OpPreparation::is_scalar_one(const c10::Scalar &scalar) {
      if (scalar.isIntegral(false)) {
        return scalar.toInt() == 1;
      } else if (scalar.isFloatingPoint()) {
        return fabs(scalar.toFloat() - 1.0) < EPSILON;
      } else {
        return false;
      }
    }

    float OpPreparation::get_scalar_float_value(const c10::Scalar &scalar) {
      float value;
      if (scalar.isFloatingPoint()) {
        value = scalar.toFloat();
      } else {
        value = (float)scalar.toInt();
      }

      return value;
    }

    int64_t OpPreparation::get_tensor_npu_format(const at::Tensor &tensor) {
      TORCH_CHECK(tensor.device().type() == torch_npu::utils::get_npu_device_type(),
                  "Expected all tensors to be on the same device. "
                  "Expected NPU tensor, please check whether the input tensor "
                  "device is correct.");
      if (NpuUtils::check_match(&tensor) || NpuUtils::check_5d_5d_match(tensor)) {
        const torch_npu::NPUStorageDesc &tensor_desc =
            torch_npu::NPUBridge::GetNpuStorageImpl(tensor)->npu_desc_;
        return tensor_desc.npu_format_;
      } else {
        return InferFormat::GuessFormatWhenContiguous(tensor);
      }
    }

    string OpPreparation::get_reduction_str(int64_t reduction) {
      string reductionStr;
      if (reduction == at::Reduction::None) {
        reductionStr = "none";
      } else if (reduction == at::Reduction::Mean) {
        reductionStr = "mean";
      } else {
        reductionStr = "sum";
      }

      return reductionStr;
    }

    c10::SmallVector<at::Tensor, N> OpPreparation::convert_tensor_list_to_small_vector(
        at::TensorList tensors) {
      c10::SmallVector<at::Tensor, N> tensorVec;
      for (int i = 0; i < tensors.size(); i++) {
        tensorVec.emplace_back(tensors[i]);
      }

      return tensorVec;
    }

    c10::SmallVector<int64_t, N> OpPreparation::convert_int_array_ref_to_small_vector(
        c10::IntArrayRef intArray) {
      c10::SmallVector<int64_t, N> intVec;
      for (int i = 0; i < intArray.size(); i++) {
        intVec.emplace_back(intArray[i]);
      }

      return intVec;
    }

    c10::SmallVector<int64_t, N> OpPreparation::get_dimlist_for_tensor(
        const at::Tensor &self) {
      c10::SmallVector<int64_t, N> dimList = {};
      for (int64_t i = 0; i < self.dim(); i++) {
        dimList.emplace_back(i);
      }
      return dimList;
    }

    int64_t OpPreparation::complete_pad(int64_t s_size, int64_t p_size, int64_t k_size,
                                        int64_t stride) {
      int64_t needpads = 0;
      int64_t sizeP = s_size + p_size * 2;
      int64_t leftLen = sizeP - k_size;
      if (stride == 0) {
        AT_ERROR("Complete_pad stride is zero!");
      }
      auto reminder = leftLen % stride;
      if (reminder != 0) {
        needpads = stride - reminder;
      }
      return needpads;
    }

    c10::SmallVector<int64_t, 3> OpPreparation::compute_output_size(
        c10::IntArrayRef input_size, // Full input tensor size.
        at::OptionalIntArrayRef output_size,
        c10::optional<c10::ArrayRef<double>> scale_factors) {
      const auto spatial_dimensions = static_cast<int64_t>(input_size.size()) - 2;
      if (output_size) {
        TORCH_CHECK(!scale_factors,
                    "Must specify exactly one of output_size and scale_factors");
        TORCH_CHECK(static_cast<int64_t>(output_size->size()) == spatial_dimensions);
        return {output_size->data(), output_size->data() + output_size->size()};
      }
      if (scale_factors) {
        TORCH_CHECK(!output_size,
                    "Must specify exactly one of output_size and scale_factors");
        TORCH_CHECK(static_cast<int64_t>(scale_factors->size()) == spatial_dimensions);
        c10::SmallVector<int64_t, 3> ret;
        for (const auto i : c10::irange(spatial_dimensions)) {
          ret.push_back(static_cast<double>(input_size[i + 2]) *
                        scale_factors.value()[i]);
        }
        return ret;
      }
      TORCH_CHECK(false,
                  "Must specify exactly one of output_size and scale_factors");
    }

    c10::optional<double> OpPreparation::get_scale_value(
        c10::optional<c10::ArrayRef<double>> scales, int idx) {
      if (!scales) {
        return c10::nullopt;
      }
      return scales->at(idx);
    }

    // OpPreparation part
    void OpPreparation::CheckOut(
        const std::initializer_list<at::Tensor> &inputs,
        at::Tensor &output,
        at::Tensor dst)
    {
      CheckOut(
          inputs,
          output,
          CalcuOpUtil::GetTensorNpuFormat(dst),
          dst.scalar_type(),
          dst.sizes());
    }

    void OpPreparation::CheckOut(
        const std::initializer_list<at::Tensor> &inputs,
        at::Tensor &output,
        at::Tensor dst,
        c10::IntArrayRef shape)
    {
      CheckOut(
          inputs,
          output, CalcuOpUtil::GetTensorNpuFormat(dst),
          dst.scalar_type(),
          shape);
    }

    void OpPreparation::CheckOut(
        const std::initializer_list<at::Tensor> &input,
        at::Tensor &output,
        int64_t format,
        at::ScalarType dtype,
        c10::IntArrayRef shape)
    {
      // Check that the outputs have no internal overlap
      // and do not share memory with inputs.
      c10::SmallVector<at::Tensor, N> inputs{input};
      c10::SmallVector<at::Tensor, N> outputs = {output};
      CalcuOpUtil::CheckMemoryOverLaps(inputs, outputs);
      TORCH_CHECK(at_npu::key::isDeviceTensor(output), "output with device ",
                  output.device(), " doesn't match the desired device NPU");
      TORCH_CHECK(output.scalar_type() == dtype, "expected dtype ",
                  dtype, " but got dtype ", output.scalar_type());

      bool is_read_write = false;
      // check if output is also an input
      for (const auto &input : inputs)
      {
        if (output.is_same(input))
        {
          is_read_write = true;
          break;
        }
      }

      // Preserve legacy resizing behavior of out=... arguments
      if (!output.sizes().equals(shape))
      {
        TORCH_CHECK(!is_read_write, "output with shape ", output.sizes(),
                    " doesn't match the broadcast shape ", shape);
        output.resize_(shape);
      }

      if (CalcuOpUtil::GetTensorNpuFormat(output) != format)
      {
        TORCH_CHECK(!is_read_write, "can not cast format when output is input");
        NPUNativeFunctions::npu_format_cast_(output, format);
      }
    }

    at::Tensor OpPreparation::CastBackToOriFormat(const at::Tensor &tensor)
    {
      auto &tensor_desc = torch_npu::NPUBridge::GetNpuStorageImpl(tensor)->npu_desc_;
      auto ret = NPUNativeFunctions::npu_format_cast(tensor, tensor_desc.origin_format_);
      return ret;
    }

    at::Tensor &OpPreparation::CastBackToOriFormat(at::Tensor &tensor)
    {
      auto &tensor_desc = torch_npu::NPUBridge::GetNpuStorageImpl(tensor)->npu_desc_;
      NPUNativeFunctions::npu_format_cast_(tensor, tensor_desc.origin_format_);
      return tensor;
    }

    at::Tensor OpPreparation::ApplyTensor(const at::Tensor &src)
    {
      return ApplyTensor(src, src.sizes());
    }

    at::Tensor OpPreparation::ApplyTensor(const at::Tensor &src, c10::IntArrayRef sizes)
    {
      return ApplyTensorWithFormat(sizes, src.options(), CalcuOpUtil::GetTensorNpuFormat(src));
    }

    at::Tensor OpPreparation::ApplyTensor(const at::Tensor &src, const c10::TensorOptions &options)
    {
      return ApplyTensorWithFormat(src.sizes(), options, CalcuOpUtil::GetTensorNpuFormat(src));
    }

    at::Tensor OpPreparation::ApplyTensor(c10::IntArrayRef sizes, const c10::TensorOptions &options, const at::Tensor &src)
    {
      return ApplyTensorWithFormat(sizes, options, CalcuOpUtil::GetTensorNpuFormat(src));
    }

    at::Tensor OpPreparation::ApplyTensorWithFormat(const at::Tensor &src, int64_t format,
                                                    bool keep_format)
    {
      return ApplyTensorWithFormat(src, src.sizes(), format, keep_format);
    }

    at::Tensor OpPreparation::ApplyTensorWithFormat(const at::Tensor &src, c10::IntArrayRef sizes, int64_t format,
                                                    bool keep_format)
    {
      return ApplyTensorWithFormat(sizes, src.options(), format, keep_format);
    }

    at::Tensor OpPreparation::ApplyTensorWithFormat(c10::IntArrayRef sizes, const c10::TensorOptions &options,
                                                    int64_t format, bool keep_format)
    {
      TORCH_CHECK(options.device().type() == at_npu::key::NativeDeviceType,
          "Expected all tensors to be on the same device. "
          "Expected NPU tensor, please check whether the input tensor device is correct.");
      auto fixFormat = InferFormat::GuessStorageFormat(sizes, (aclFormat)format);
      return NPUNativeFunctions::unsafe_empty_with_format(
          sizes, optTypeMetaToScalarType(options.dtype_opt()), options.layout_opt(),
          options.device_opt(), options.pinned_memory_opt(), fixFormat, keep_format);
    }

    at::Tensor OpPreparation::ApplyTensorWithSizes(c10::IntArrayRef sizes, const c10::TensorOptions &options)
    {
      auto format = InferFormat::GuessBaseFormat(sizes);
      return NPUNativeFunctions::empty_with_format(
          sizes, optTypeMetaToScalarType(options.dtype_opt()), options.layout_opt(),
          options.device_opt(), options.pinned_memory_opt(), format);
    }

    void OpPreparation::CheckMemory(const std::initializer_list<at::Tensor> &inputs, const std::initializer_list<at::Tensor> &outputs)
    {
      c10::SmallVector<at::Tensor, N> in = inputs;
      c10::SmallVector<at::Tensor, N> out = outputs;
      CalcuOpUtil::CheckMemoryOverLaps(in, out);
    }

    bool OpPreparation::IsCPUScalar(const at::Tensor &tensor) {
      if (tensor.dim() == 0 && !at_npu::key::isDeviceTensor(tensor)) {
        return true;
      }
      return false;
    }

    static bool check_inplace_tensor(const std::initializer_list<at::Tensor> &src_list, at::Tensor &dst)
    {
      bool is_inplace_tensor = false;
      // check whether dst is contained in src_list
      for (const auto &src : src_list) {
        if (dst.is_same(src)) {
          is_inplace_tensor = true;
          break;
        }
      }
      return is_inplace_tensor;
    }

    static void check_tensor_size(const std::initializer_list<at::Tensor> &src_list, at::Tensor &dst,
                                  c10::IntArrayRef expect_size)
    {
      bool is_inplace = check_inplace_tensor(src_list, dst);
      // Preserve legacy resizing behavior of out=... arguments
      if (!dst.sizes().equals(expect_size)) {
        TORCH_CHECK(!is_inplace, "output with shape ", dst.sizes(), " doesn't match the broadcast shape ",
                    expect_size);
        dst.resize_(expect_size);
      }
      return;
    }

    void OpPreparation::check_tensor(const std::initializer_list<at::Tensor> &src_list, at::Tensor &dst,
                                     at::ScalarType expect_dtype, c10::IntArrayRef expect_size)
    {
      check_memory(src_list, {dst});
      TORCH_CHECK(at_npu::key::isDeviceTensor(dst), "output with device ", dst.device(),
                  " doesn't match the desired device NPU");
      TORCH_CHECK(dst.scalar_type() == expect_dtype, "expected dtype ", expect_dtype, " but got dtype ",
                  dst.scalar_type());
      check_tensor_size(src_list, dst, expect_size);
    }

    void OpPreparation::check_tensor(const std::initializer_list<at::Tensor> &src_list, at::Tensor &dst,
                                     c10::IntArrayRef expect_size)
    {
      check_memory(src_list, {dst});
      TORCH_CHECK(at_npu::key::isDeviceTensor(dst), "output with device ", dst.device(),
                  " doesn't match the desired device NPU");
      check_tensor_size(src_list, dst, expect_size);
    }

    void OpPreparation::check_tensor(const std::initializer_list<at::Tensor> &src_list, at::Tensor &dst,
                                     const at::Tensor &expect_tensor)
    {
      check_tensor(src_list, dst, expect_tensor.scalar_type(), expect_tensor.sizes());
    }

    void OpPreparation::check_tensor(const std::initializer_list<at::Tensor> &src_list, at::Tensor &dst,
                                     const at::Tensor &expect_tensor, c10::IntArrayRef expect_size)
    {
      check_tensor(src_list, dst, expect_tensor.scalar_type(), expect_size);
    }

    void OpPreparation::check_memory(const std::initializer_list<at::Tensor> &inputs,
                                     const std::initializer_list<at::Tensor> &outputs)
    {
      c10::SmallVector<at::Tensor, N> in = inputs;
      c10::SmallVector<at::Tensor, N> out = outputs;
      CalcuOpUtil::CheckMemoryOverLaps(in, out);
    }

    at::Tensor OpPreparation::cast_to_ori_format(const at::Tensor &tensor)
    {
      auto &tensor_desc = torch_npu::NPUBridge::GetNpuStorageImpl(tensor)->npu_desc_;
      auto ret = NPUNativeFunctions::npu_format_cast(tensor, tensor_desc.origin_format_);
      return ret;
    }

    at::Tensor &OpPreparation::cast_to_ori_format(at::Tensor &tensor)
    {
      auto &tensor_desc = torch_npu::NPUBridge::GetNpuStorageImpl(tensor)->npu_desc_;
      NPUNativeFunctions::npu_format_cast_(tensor, tensor_desc.origin_format_);
      return tensor;
    }

    at::Tensor OpPreparation::apply_tensor(const at::Tensor &src)
    {
      return apply_tensor(src, src.sizes());
    }

    at::Tensor OpPreparation::apply_tensor(const at::Tensor &src, c10::IntArrayRef sizes)
    {
      return apply_tensor_with_format(sizes, src.options(), CalcuOpUtil::GetTensorNpuFormat(src));
    }

    at::Tensor OpPreparation::apply_tensor(const at::Tensor &src, const c10::TensorOptions &options)
    {
      return apply_tensor_with_format(src.sizes(), options, CalcuOpUtil::GetTensorNpuFormat(src));
    }

    at::Tensor OpPreparation::apply_tensor(c10::IntArrayRef sizes, const c10::TensorOptions &options,
                                           const at::Tensor &src)
    {
      return apply_tensor_with_format(sizes, options, CalcuOpUtil::GetTensorNpuFormat(src));
    }

    at::Tensor OpPreparation::apply_tensor_with_format(const at::Tensor &src, int64_t format, bool keep_format)
    {
      return apply_tensor_with_format(src, src.sizes(), format, keep_format);
    }

    at::Tensor OpPreparation::apply_tensor_with_format(const at::Tensor &src, c10::IntArrayRef sizes, int64_t format,
                                                       bool keep_format)
    {
      return apply_tensor_with_format(sizes, src.options(), format, keep_format);
    }

    at::Tensor OpPreparation::apply_tensor_with_format(c10::IntArrayRef sizes, const c10::TensorOptions &options,
                                                       int64_t format, bool keep_format)
    {
      TORCH_CHECK(options.device().type() == at_npu::key::NativeDeviceType,
          "Expected all tensors to be on the same device. "
          "Expected NPU tensor, please check whether the input tensor device is correct.");
      auto fixFormat = InferFormat::GuessStorageFormat(sizes, (aclFormat)format);
      return NPUNativeFunctions::unsafe_empty_with_format(
          sizes, optTypeMetaToScalarType(options.dtype_opt()), options.layout_opt(),
          options.device_opt(), options.pinned_memory_opt(), fixFormat, keep_format);
    }

    at::Tensor OpPreparation::apply_tensor_with_sizes(c10::IntArrayRef sizes, const c10::TensorOptions &options)
    {
      auto format = InferFormat::GuessBaseFormat(sizes);
      return NPUNativeFunctions::empty_with_format(
          sizes, optTypeMetaToScalarType(options.dtype_opt()), options.layout_opt(),
          options.device_opt(), options.pinned_memory_opt(), format);
    }

    bool OpPreparation::is_cpu_scalar(const at::Tensor &tensor) {
      if (tensor.dim() == 0 && !at_npu::key::isDeviceTensor(tensor)) {
        return true;
      }
      return false;
    }

  } // namespace native
} // namespace at_npu
