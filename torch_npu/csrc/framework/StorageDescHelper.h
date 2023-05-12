// Copyright (c) 2020 Huawei Technologies Co., Ltd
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

#pragma once

#include <ATen/ATen.h>
#include "torch_npu/csrc/framework/utils/NPUDefinition.h"
#include "torch_npu/csrc/framework/TensorDescHelper.h"

namespace at_npu
{
  namespace native
  {

    class StorageDescHelper
    {
    public:
      // Get Part
      // sizes, strides in StorageDesc are same as those in MetaData
      static bool MetaDataAreMatch(const at::Tensor *tensor);
      // storage offset are match, the npu only support offset == 0
      static inline bool OffsetAreMatch(const at::Tensor *tensor) {return tensor->storage_offset() == 0;};

      // calculate storage size need by npu memory
      static int64_t GetMemorySize(const at::Tensor &dst);
      static int64_t GetMemorySize(const c10::IntArrayRef& size, aclFormat format);
      // Calculate the valid memory size of the tensor, because of view operator and so on.
      static int64_t GetValidMemorySize(const at::Tensor &tensor);

      static FormatShape ComputeStrideFromShape(const FormatShape &shape);

      // need to remove later
      static void ReflushDescBySelf(const at::Tensor &src);

    private:
      // Get Part
      static bool IsSameSize(const c10::SmallVector<int64_t, 5> &a, const c10::IntArrayRef &b);
      static int64_t GetMemorySize(const torch_npu::NPUTensorDesc &dst);
    };

  } // namespace native
} // namespace at_npu
