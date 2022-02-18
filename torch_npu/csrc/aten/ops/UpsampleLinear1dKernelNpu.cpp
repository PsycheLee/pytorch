// Copyright (c) 2020 Huawei Technologies Co., Ltd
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

static inline void upsample_linear1d_check(
    const at::Tensor& self,
    at::IntArrayRef output_size) {
  TORCH_CHECK(
      output_size.size() == 1,
      "It is expected output_size equals to 1, but got size ",
      output_size.size());

  TORCH_CHECK(
      (self.size(1) != 0 && self.size(2) != 0) && self.dim() == 3,
      "Non-empty 3D data tensor expected but got a tensor with sizes ",
      self.sizes());
  
  int64_t input_width = self.size(2);
  int64_t output_width = output_size[0];
  
  TORCH_CHECK(
      input_width > 0 && output_width > 0,
      "Input and output sizes should be greater than 0, but got input (W: ",
      input_width,
      ") and output (W: ",
      output_width,
      ")");
}

c10::SmallVector<NPUTensorDesc, N> upsample_linear1d_npu_input(
    const c10::SmallVector<at::Tensor, N>& inputTensor) {
  return CalcuOpUtil::create_npu_input_tensor_desc(inputTensor);
}

c10::SmallVector<NPUTensorDesc, N> upsample_linear1d_npu_output(
    const c10::SmallVector<at::Tensor, N>& outputTensor) {
  return CalcuOpUtil::create_npu_output_tensor_desc(outputTensor);
}

c10::SmallVector<NPUAttrDesc, N> upsample_linear1d_npu_attr(
    const at::Tensor& self,
    at::IntArrayRef output_size,
    bool align_corners,
    c10::optional<double> scales) {
  NPUAttrDesc npuAttrSizes = NPUAttrDesc("sizes", output_size);
  // If the value of scales is not passed in, then according to the formula:
  // scale = output_size / input.dim3
  // to calculate the value of scale
  c10::SmallVector<float, N> sc = {};
  if (scales.has_value()) {
    sc.push_back(scales.value());
  } else {
    float temp = float(output_size[0]) / float(self.size(3));
    sc.push_back(temp);
  }
  NPUAttrDesc npuAttrScales = NPUAttrDesc("scales", sc);

  string coordinate_transformation_mode =
      align_corners ? "align_corners" : "half_pixel";
  NPUAttrDesc npuAttrCoordinateTransformationMode = NPUAttrDesc(
      "coordinate_transformation_mode", coordinate_transformation_mode);

  string mode = "linear";
  NPUAttrDesc npuAttrMode = NPUAttrDesc("mode", mode);

  // required attr
  c10::SmallVector<NPUAttrDesc, N> attrs = {
      npuAttrSizes,
      npuAttrCoordinateTransformationMode,
      npuAttrMode,
      npuAttrScales};
  return attrs;
}

at::Tensor& NPUNativeFunctions::upsample_linear1d_out(
    const at::Tensor& self,
    at::IntArrayRef output_size,
    bool align_corners,
    c10::optional<double> scales,
    at::Tensor& result) {
  upsample_linear1d_check(self, output_size);
  // Since only NCHW format input is currently supported, first convert the
  // input self (3 dimensions) to 4 dimensions as the input of npu
  auto input_4dim = self.unsqueeze(2);
  // constructs the input and output NPUTensorDesc
  auto inputs = upsample_linear1d_npu_input({input_4dim});
  auto outputs = upsample_linear1d_npu_output({result});

  // constructs the attr of the NPUAttrDesc
  auto attrs = upsample_linear1d_npu_attr(input_4dim, output_size, align_corners, scales);

  // executing the NPU operator
  CalcuOpUtil::execute_npu_operate("ResizeD", inputs, outputs, attrs);
  return result;
}

at::Tensor NPUNativeFunctions::upsample_linear1d(
    const at::Tensor& self,
    at::IntArrayRef output_size,
    bool align_corners,
    c10::optional<double> scales) {
  // calculate the output size
  auto outputSize = upsample_linear1d_npu_output_size(
      self, output_size, align_corners, scales);
  
  // construct the output tensor of the NPU
  at::Tensor result = OpPreparation::ApplyTensorWithSizes(outputSize, self.options());

  // calculate the output result of the NPU
  NPUNativeFunctions::upsample_linear1d_out(
      self, output_size, align_corners, scales, result);

  return result;
}
} // namespace native
} // namespace at_npu