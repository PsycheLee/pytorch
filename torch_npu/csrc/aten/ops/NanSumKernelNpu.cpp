// Copyright (c) 2020, Huawei Technologies.All rights reserved.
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
    at::Tensor &nansum_out_npu_no_dtype(
        at::Tensor &result,
        const at::Tensor &self,
        at::IntArrayRef dim,
        bool keepdim,
        bool ignore_nan)
    {
      c10::ScalarType inType = self.scalar_type();
      if((inType == c10::ScalarType::Float) || (inType == c10::ScalarType::Half) || (inType == c10::ScalarType::Double)){
        at::Tensor get_nan = isnan(self);
        at::Scalar value = 0;
        at::Tensor temp_self = self.masked_fill_(get_nan, value);
      }

      c10::SmallVector<int64_t, N> dimList;
      if (dim.empty())
      {
        dimList = CalcuOpUtil::get_dimlist_for_tensor(self);
      }
      else
      {
        dimList = c10::SmallVector<int64_t, N>(dim);
      }
      OpCommand cmd;
      cmd.Name("ReduceSum")
          .Input(self)
          .Input(dimList)
          .Output(result)
          .Attr("keep_dims", keepdim)
          .Attr("ignore_nan", false)
          .Run();
      return result;
    }
    
    at::Tensor &NPUNativeFunctions::nansum_out(
        const at::Tensor &self,
        at::IntArrayRef dim,
        bool keepdim,
        c10::optional<c10::ScalarType> dtype,
        at::Tensor &result){
          auto outputSize = reduce_ops_npu_output_size(self, dim, keepdim);
          auto dstType = self.scalar_type();
          if (dtype.has_value())
          {
            dstType = dtype.value();
          }

          OpPreparation::CheckOut(
              {self},
              result,
              ACL_FORMAT_ND,
              dstType,
              outputSize);

          OpPipeWithDefinedOut pipe;
          pipe.CheckMemory({self}, {result});
          if(result.scalar_type() == self.scalar_type()){
            return nansum_out_npu_no_dtype(result, self, dim, false, true);
          }
          return nansum_out_npu_no_dtype(result, self.toType(dstType), dim, false, true);
        }
    
    at::Tensor NPUNativeFunctions::nansum(
        const at::Tensor &self,
        at::IntArrayRef dim,
        bool keepdim,
        c10::optional<c10::ScalarType> dtype)
    {
      auto outputSize = reduce_ops_npu_output_size(self, dim, keepdim);
      auto selfSize = self.sizes();

      for (int64_t i = 0; i < selfSize.size(); i++)
      {
        if (selfSize[i] == 0)
        {
          return at::zeros(outputSize, self.options());
        }
      }
      int64_t npu_format = CalcuOpUtil::get_tensor_npu_format(self);
      // scalar scene no support nz
      if (outputSize.empty() || outputSize.size() < 4)
      {
        npu_format = ACL_FORMAT_ND;
      }
      
      // construct the output tensor of the NPU
      c10::ScalarType dstType = self.scalar_type();
      if(dtype.has_value()){
        dstType = dtype.value();
      }
      at::Tensor result = OpPreparation::ApplyTensorWithFormat(
          outputSize, self.options().dtype(dstType), npu_format);
      if(result.scalar_type() == self.scalar_type()){
        return nansum_out_npu_no_dtype(result, self, dim, keepdim, true);
      }else{
        return nansum_out_npu_no_dtype(result, self.toType(dstType), dim, keepdim, true);
      }
      }
    
    at::Tensor NPUNativeFunctions::nansum(const at::Tensor &self, c10::optional<c10::ScalarType> dtype)
    {
      return NPUNativeFunctions::nansum(self, c10::SmallVector<int64_t, N>{}, false, dtype);
    }

  } // namespace native
} // namespace at_npu