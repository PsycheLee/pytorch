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

#include "torch_npu/csrc/framework/StorageDescHelper.h"
#include "torch_npu/csrc/framework/FormatHelper.h"
#include "torch_npu/csrc/framework/InferFormat.h"
#include <c10/util/accumulate.h>

namespace at_npu
{
  namespace native
  {

    bool StorageDescHelper::MetaDataAreMatch(const at::Tensor *tensor)
    {
      auto &desc = torch_npu::TensorDescHelper::get_tensor_desc(*tensor);
      return IsSameSize(desc.base_sizes_, tensor->sizes()) && IsSameSize(desc.base_strides_, tensor->strides());
    }

    bool StorageDescHelper::IsSameSize(const c10::SmallVector<int64_t, 5> &a, const c10::IntArrayRef &b)
    {
      if (a.size() == b.size())
      {
        return std::equal(a.begin(), a.end(), b.begin());
      }
      return false;
    }

    FormatShape StorageDescHelper::ComputeStrideFromShape(const FormatShape &shape)
    {
      FormatShape compute_stride = shape;
      compute_stride[shape.size() - 1] = 1;
      for (auto i = shape.size() - 1; i > 0; i--)
      {
        compute_stride[i - 1] = shape[i] * compute_stride[i];
      }
      return compute_stride;
    }
    void StorageDescHelper::ReflushDescBySelf(const at::Tensor &src)
    {
      auto &desc = torch_npu::TensorDescHelper::get_tensor_desc(src);
      desc.base_sizes_ = src.sizes();
      desc.storage_sizes_ = src.sizes();
      desc.base_strides_ = src.strides();
    }

    int64_t StorageDescHelper::GetMemorySize(const torch_npu::NPUTensorDesc &desc)
    {
      const auto &physical_size = FormatHelper::GetStorageSizes(desc);
      return c10::multiply_integers(physical_size);
    }

    int64_t StorageDescHelper::GetMemorySize(const at::Tensor &dst)
    {
      auto desc = torch_npu::TensorDescHelper::get_tensor_desc(dst);
      return GetMemorySize(desc);
    }

    int64_t StorageDescHelper::GetMemorySize(const c10::IntArrayRef& size, aclFormat format)
    {
      const auto &physical_size = FormatHelper::GetStorageSizes(format, size);
      return c10::multiply_integers(physical_size);
    }

    int64_t StorageDescHelper::GetValidMemorySize(const at::Tensor &tensor)
    {
      int64_t real_bytes = 0;
      for (int64_t i = tensor.dim() - 1; i >= 0; i--)
      {
        real_bytes += (tensor.size(i) - 1) * tensor.stride(i);
      }
      return real_bytes + 1;
    }

  } // namespace native
} // namespace at_npu

