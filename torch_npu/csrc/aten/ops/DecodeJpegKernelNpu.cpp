// Copyright (c) 2022, Huawei Technologies.All rights reserved.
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

namespace at_npu
{
  namespace native
  {

    at::Tensor &decode_jpeg_out(
        const at::Tensor &self,
        c10::SmallVector<int64_t, SIZE> outputSize,
        int64_t channels,
        int64_t ratio,
        bool fancy_upscaling,
        bool try_recover_truncated,
        double acceptable_fraction,
        std::string dct_method,
        at::Tensor &result)
    {
      OpCommand cmd;
      cmd.Name("DecodeJpeg")
          .Input(self)
          .Output(result)
          .Attr("channels", channels)
          .Attr("ratio", ratio)
          .Attr("fancy_upscaling", fancy_upscaling)
          .Attr("try_recover_truncated", try_recover_truncated)
          .Attr("acceptable_fraction", (float)acceptable_fraction)
          .Attr("dct_method", dct_method)  
          .Run();

      return result;
    }

    at::Tensor NPUNativeFunctions::decode_jpeg(
        const at::Tensor &self,
        at::IntArrayRef image_shape,
        int64_t channels,
        int64_t ratio,
        bool fancy_upscaling,
        bool try_recover_truncated,
        double acceptable_fraction,
        std::string dct_method)
    {
      // calculate the output size
      auto outputSize = decode_jpeg_npu_output_size(image_shape, channels);

      at::Tensor result = OpPreparation::ApplyTensorWithFormat(
          outputSize,
          self.options().dtype(at::kByte),
          ACL_FORMAT_NHWC);

      // calculate the output result of the NPU
      decode_jpeg_out(
          self,
          outputSize, channels,
          ratio, fancy_upscaling, try_recover_truncated, acceptable_fraction, dct_method,
          result);

      return result;
    }

  } // namespace native
} // namespace at_npu