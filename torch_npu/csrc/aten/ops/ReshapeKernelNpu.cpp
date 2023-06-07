// Copyright (c) 2021 Huawei Technologies Co., Ltd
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

#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/framework/StorageDescHelper.h"
#include "torch_npu/csrc/aten/common/InnerNpuNativeFunction.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"
#include "torch_npu/csrc/core/npu/NPURunMode.h"
#include <c10/core/TensorImpl.h>

namespace at_npu {
namespace native {

at::Tensor& npu_reshape_out_nocheck(
    const at::Tensor& src,
    at::IntArrayRef shape,
    bool can_refresh,
    at::Tensor& result) {
  if (c10_npu::NpuRunMode::IsGraphMode()) {
    std::vector<int64_t> out_strides = at::detail::defaultStrides(shape);
    if (result.sizes() != shape || result.strides() != out_strides) {
      auto allow_flag =
          result.unsafeGetTensorImpl()->allow_tensor_metadata_change();
      result.unsafeGetTensorImpl()->set_allow_tensor_metadata_change(true);
      StorageDescHelper::SetDesc(result, shape, out_strides);
      result.unsafeGetTensorImpl()->set_allow_tensor_metadata_change(allow_flag);
    }

    OpCommand cmd;
    cmd.Name("Reshape")
        .InputWithoutContiguous(src)
        .Input(shape, at::kLong)
        .Output(result)
        .Run();
  } else if (can_refresh) {
    StorageDescHelper::SetDesc(
        result,
        array_to_small_vector(result.sizes()),
        array_to_small_vector(result.strides()));
  } else {
    copy_d2d_by_memcpy(
        result,
        src,
        c10::multiply_integers(torch_npu::NPUBridge::GetNpuStorageImpl(result)->get_npu_desc().storage_sizes_));
  }
  return result;
}

at::Tensor npu_reshape_out_complex(
    const at::Tensor& src,
    at::IntArrayRef shape,
    bool can_refresh) {
  at::Tensor real_src = at::native::view_as_real(src);
  bool trans_type = (real_src.scalar_type() == at::kDouble);
  real_src = trans_type ? NPUNativeFunctions::npu_dtype_cast(src, at::kFloat) : real_src;

  torch_npu::NPUStorageDesc& src_desc = torch_npu::NPUBridge::GetNpuStorageImpl(src)->npu_desc_;
  src_desc.base_sizes_ = real_src.sizes();
  src_desc.base_strides_ = real_src.strides();

  auto chunk_real = real_src.chunk(2, -1);
  at::Tensor real = chunk_real[0];
  at::Tensor imag = chunk_real[1];

  auto new_shape = array_to_small_vector(shape);
  new_shape.emplace_back(1);

  at::Tensor real_reshape = OpPreparation::ApplyTensor(real, new_shape);
  at::Tensor imag_reshape = OpPreparation::ApplyTensor(imag, new_shape);

  at::Tensor real_contiguous = real.is_contiguous() ? real : real.contiguous();
  at::Tensor imag_contiguous = imag.is_contiguous() ? imag : imag.contiguous();

  real_reshape = npu_reshape_out_nocheck(real_contiguous, new_shape, can_refresh, real_reshape);
  imag_reshape = npu_reshape_out_nocheck(imag_contiguous, new_shape, can_refresh, imag_reshape);

  std::vector<at::Tensor> final_result;
  final_result.push_back(real_reshape);
  final_result.push_back(imag_reshape);

  auto cat_res = NPUNativeFunctions::cat(final_result, -1);
  cat_res = trans_type ? NPUNativeFunctions::npu_dtype_cast(cat_res, at::kDouble) : cat_res;
  at::Tensor res = at::native::view_as_complex(cat_res);
  return res;
}

at::Tensor& NPUNativeFunctions::npu_reshape_out(
    const at::Tensor& src,
    at::IntArrayRef shape,
    bool can_refresh,
    at::Tensor& result) {
  if (src.is_complex()) {
    at::Tensor result_cp = npu_reshape_out_complex(src, shape, can_refresh);
    result.copy_(result_cp);
    return result;
  }
  return npu_reshape_out_nocheck(src, shape, can_refresh, result);
}

at::Tensor NPUNativeFunctions::npu_reshape(const at::Tensor& self, at::IntArrayRef shape, bool can_refresh) {
  // construct the output tensor of the NPU
  at::Tensor result = OpPreparation::ApplyTensorWithFormat(
      shape, self.options(), CalcuOpUtil::GetTensorNpuFormat(self));
  NPUNativeFunctions::npu_reshape_out(self, shape, can_refresh, result);

  return result;
}

} // namespace native
} // namespace at_npu
