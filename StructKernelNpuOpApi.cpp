// Copyright (c) 2024 Huawei Technologies Co., Ltd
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

// #include <ATen/native/TypeProperties.h>
// #include "op_plugin/AclOpsInterface.h"
// #include "op_plugin/OpApiInterface.h"
// #include "op_plugin/utils/op_api_common.h"
#include <torch/library.h>
#include <torch/csrc/autograd/custom_function.h>
#include <torch/extension.h>
#include "op_plugin/include/npu_cpp_extension.h"

namespace op_api {
using npu_preparation = at_npu::native::OpPreparation;
using namespace op_plugin::utils;
using namespace op_infer;

at::Tensor npu_fast_gelu_custom(const at::Tensor & self)
{
    // auto output_size_0 = self.sizes();
    // auto output_dtype_0 = self.scalar_type();
    // at::Tensor out = npu_preparation::apply_tensor_without_format(output_size_0,
    //                                                             self.options().dtype(output_dtype_0));
    at::Tensor out = at::empty_like(self);
    EXEC_NPU_CMD_EXT(aclnnFastGelu, self, out);
    return out;
}

at::Tensor npu_fast_gelu_custom_backward(const at::Tensor & grad, const at::Tensor & self)
{
    // auto output_size_0 = grad.sizes();
    // auto output_dtype_0 = grad.scalar_type();
    // at::Tensor out = npu_preparation::apply_tensor_without_format(output_size_0,
    //                                                             grad.options().dtype(output_dtype_0));
    at::Tensor out = at::empty_like(grad);
    EXEC_NPU_CMD_EXT(aclnnFastGeluBackward, grad, self, out);
    return out;
}

}  // namespace op_api
