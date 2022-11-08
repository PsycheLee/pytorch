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

#include "torch_npu/csrc/framework/utils/CalcuOpUtil.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include "torch_npu/csrc/aten/NPUNativeFunctions.h"

namespace at_npu{
namespace native{
namespace{
c10::SmallVector<int64_t, SIZE> diagonal_npu_output_size(
    const at::Tensor &self, 
    int64_t offset, int64_t dim1, int64_t dim2){
    c10::SmallVector<int64_t, SIZE> shape;
    for (int64_t dim = 0; dim < self.dim(); dim++)
    {
        if (dim != dim1 && dim != dim2)
        {
            shape.emplace_back(self.size(dim));
        }
    }
    int64_t dsize = 0;
    if (offset >= 0)
    {
        dsize = std::max<int64_t>(std::min(self.size(dim1), self.size(dim2) - offset), 0);
    }
    else
    {
        dsize = std::max<int64_t>(std::min(self.size(dim1) + offset, self.size(dim2)), 0);
    }
    shape.emplace_back(dsize);
    return shape;
}
}

at::Tensor &diagonal_out_npu_nocheck(
    at::Tensor &result, 
    const at::Tensor &self, 
    int64_t offset, int64_t dim1, int64_t dim2){
    OpCommand cmd;
    cmd.Name("Diagonal")
        .Input(self)
        .Output(result)
        .Attr("offset", offset)
        .Attr("dim1", dim1)
        .Attr("dim2", dim2)
        .Run();
    return result;
}

at::Tensor NPUNativeFunctions::diagonal(
    const at::Tensor &self, 
    int64_t offset, int64_t dim1, int64_t dim2){
    TORCH_CHECK((self.dim() >= 2), "Input should be at least 2-dimensional, but got ", self.dim());
    dim1 = make_wrap_dim(dim1, self.dim());
    dim2 = make_wrap_dim(dim2, self.dim());
    TORCH_CHECK((dim1 != dim2), "dim1 and dim2 cannot be identical.");
    auto output_size = diagonal_npu_output_size(self, offset, dim1, dim2);
    at::Tensor result = OpPreparation::ApplyTensor(self, output_size);
    diagonal_out_npu_nocheck(result, self, offset, dim1, dim2);
    return result;
}

at::Tensor NPUNativeFunctions::diagonal(
    const at::Tensor &self, 
    at::Dimname outdim, at::Dimname dim1, at::Dimname dim2, int64_t offset){
    auto result = NPUNativeFunctions::diagonal(self, offset, dimname_to_position(self, dim1), dimname_to_position(self, dim2));
    std::vector<at::Dimname> new_names = result.names().vec();
    new_names[new_names.size() - 1] = outdim;
    return result.refine_names(new_names);
}
} // namespace native
} // namespace at_npu