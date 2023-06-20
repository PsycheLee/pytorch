// Copyright (c) 2023 Huawei Technologies Co., Ltd
// Copyright (c) 2019, Facebook CORPORATION.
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
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu {
namespace native {

at::Tensor& NPUNativeFunctions::tensordot_out(
    const at::Tensor& input1,
    const at::Tensor& input2,
    at::IntArrayRef dims1,
    at::IntArrayRef dims2,
    at::Tensor& result) {
  at::Tensor result_tmp = at::tensordot(input1, input2, dims1, dims2);
  auto result_dtype = result_tmp.scalar_type();
  auto output_tensor_dtype = result.scalar_type();
  auto output_device = result.device();
  auto input1_device = input1.device();
  auto input2_device = input2.device();
  TORCH_CHECK(
      (output_device == input1_device) && (input1_device == input2_device),
      "tensordot: Expected the output and input tensors to be on the "
      "same device, but got the output tensor on ",
      (output_device.type() == at_npu::key::NativeDeviceType ? "npu" : "cpu"),
      ", input tensor a on ",
      (input1_device.type() == at_npu::key::NativeDeviceType ? "npu" : "cpu"),
      ", and input tensor b on ",
      (input2_device.type() == at_npu::key::NativeDeviceType ? "npu!" : "cpu!"));
  TORCH_CHECK(
      result_dtype == output_tensor_dtype,
      "tensordot: Expected the output tensor to have dtype ", result_dtype,
      ", but got an output tensor with dtype ", output_tensor_dtype);
  if (!result.sizes().equals(result_tmp.sizes())) {
    result.resize_as_(result_tmp);
  }
  result.copy_(result_tmp);
  return result;
}

} // namespace native
} // namespace at_npu
