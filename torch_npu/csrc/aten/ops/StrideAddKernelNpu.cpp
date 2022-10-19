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

#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/framework/utils/KernelNpuOutputSize.h"
#include "torch_npu/csrc/framework/utils/NpuUtils.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu
{
  namespace native
  {
    at::Tensor &stride_add_out_npu_nocheck(
        at::Tensor &result,
        const at::Tensor &self,
        const at::Tensor &other,
        c10::Scalar offset1,
        c10::Scalar offset2,
        c10::Scalar c1_len)
    {
      OpCommand cmd;
      cmd.Name("StrideAdd")
         .Input(self, "x1", ACL_FORMAT_NCHW)
         .Input(other, "x2", ACL_FORMAT_NCHW)
         .Output(result, "y", ACL_FORMAT_NCHW)
         .Attr("x1_c1_offset", (int64_t)offset1.toInt())
         .Attr("x2_c1_offset", (int64_t)offset2.toInt())
         .Attr("c1_len", (int64_t)c1_len.toInt())
         .Run();
      return result;
    }

    at::Tensor NPUNativeFunctions::npu_stride_add(
        const at::Tensor &self,
        const at::Tensor &other,
        c10::Scalar offset1,
        c10::Scalar offset2,
        c10::Scalar c1_len)
    {
      // calculate the output size
      auto outputSize = array_to_small_vector(self.sizes());
      if (CalcuOpUtil::get_tensor_npu_format(self) == ACL_FORMAT_NC1HWC0) {
        outputSize[1] = c1_len.toInt();
      } else {
        outputSize[1] = c1_len.toInt() * 16;
      }

      // construct the output at::Tensor of the NPU
      at::Tensor result = OpPreparation::ApplyTensorWithFormat(
          outputSize, self.options(), CalcuOpUtil::get_tensor_npu_format(self));

      // calculate the output result of the NPU
      stride_add_out_npu_nocheck(result, self, other, offset1, offset2, c1_len);

      return result;
    }

  } // namespace native
} // namespace at
