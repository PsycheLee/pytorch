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

#include "torch_npu/csrc/aten/NPUNativeOpApiFunctions.h"
#include "torch_npu/csrc/aten/common/InnerNpuNativeFunction.h"
#include "torch_npu/csrc/aten/ops/op_api/op_api_common.h"
#include "torch_npu/csrc/core/npu/register/OptionsManager.h"
#include "torch_npu/csrc/framework/interface/EnvVariables.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"
#include <ATen/NamedTensorUtils.h>

namespace at_npu {
namespace native {

static c10::SmallVector<int64_t, SIZE>
get_npu_output_size(const at::Tensor &tensor1, const at::Tensor &tensor2) {
  c10::SmallVector<int64_t, SIZE> outputSize;

  auto dimTensor1 = tensor1.dim();
  auto dimTensor2 = tensor2.dim();
  // tensor1 dims=1 & tensor2 dims=1
  if (dimTensor1 == 1 && dimTensor2 == 1) {
    outputSize = {};

    // tensor1 dims=2 & tensor2 dims=1
  } else if (dimTensor1 == 2 && dimTensor2 == 1) {
    auto size1 = c10::SmallVector<int64_t, SIZE>{tensor1.size(0), 1};
    auto size2 = c10::SmallVector<int64_t, SIZE>{1};
    outputSize = tensor1.size(0) > 1 ? size1 : size2;

    // tensor1 dims=1 & tensor2 dims=2
  } else if (dimTensor1 == 1 && dimTensor2 == 2) {
    outputSize = {tensor2.size(1)};

    // tensor1 dims=2 & tensor2 dims=2
  } else if (dimTensor1 == 2 && dimTensor2 == 2) {
    outputSize = {tensor1.size(0), tensor2.size(1)};

    // tensor1 dims>=3 & tensor2 dims=1 or 2
  } else if (dimTensor1 >= 3 && (dimTensor2 == 1 || dimTensor2 == 2)) {
    // bysteven: t1:(N, n, m) * t2:(m, p)
    auto size1 = tensor1.sizes();
    auto tmp = std::vector<int64_t>{tensor2.size(0), 1};
    auto size2 = dimTensor2 == 1 ? tmp : tensor2.sizes();
    outputSize.insert(outputSize.end(), size1.begin(), size1.end() - 1);
    if (dimTensor2 > 1) {
      outputSize.push_back(size2[dimTensor2 - 1]);
    }

    // tensor1 dims=1 or 2 & tensor2 dims>=3
  } else if ((dimTensor1 == 1 || dimTensor1 == 2) && dimTensor2 >= 3) {
    auto tmp = c10::SmallVector<int64_t, SIZE>{1, tensor1.size(0)};
    auto size1 = dimTensor1 == 1 ? tmp : tensor1.sizes();
    auto size2 = tensor2.sizes();
    outputSize.insert(outputSize.end(), size2.begin(), size2.end() - 2);
    if (dimTensor1 > 1) {
      outputSize.push_back(size1[0]);
    }
    outputSize.push_back(size2[dimTensor2 - 1]);

    // tensor1 dims>=3 & tensor2 dims>=3
  } else if (dimTensor1 >= 3 && dimTensor2 >= 3) {
    // t1:(b1, n, m1) * t2:(x2, m2, p)
    int64_t n = tensor1.size(-2);
    at::IntArrayRef batchTensor1(tensor1.sizes().data(), dimTensor1 - 2);
    int64_t p = tensor2.size(-1);
    at::IntArrayRef batchTensor2(tensor2.sizes().data(), dimTensor2 - 2);
    std::vector<int64_t> expandBatchPortion =
        at::infer_size(batchTensor1, batchTensor2);
    std::vector<int64_t> output_expand_size(expandBatchPortion);
    output_expand_size.insert(output_expand_size.end(), {n, p});
    outputSize = output_expand_size;

  } else {
    std::cout << "ERROR sizes: "
              << "(" << dimTensor1 << ", " << dimTensor2 << ")" << std::endl;
    return {0};
  }

  return outputSize;
}

at::Tensor matmul_opt_npu_opapi(c10::optional<at::Tensor> out_opt,
                                const at::Tensor &tensor1,
                                const at::Tensor &tensor2) {

  at::NoNamesGuard guard;

  at::Tensor out;
  if (out_opt.has_value()) {
    out = out_opt.value();
  } else {
    auto outputSize = get_npu_output_size(tensor1, tensor2);
    out = OpPreparation::ApplyTensorWithFormat(outputSize, tensor1.options(),
                                               ACL_FORMAT_ND);
  }

  int8_t cubeMathType = 1; // allow dicrease precision
  EXEC_NPU_CMD(aclnnMatmul, tensor1, tensor2, out, cubeMathType);
  return out;
}

at::Tensor NPUNativeOpApiFunctions::matmul(const at::Tensor &tensor1,
                                           const at::Tensor &tensor2) {
  auto maybe_outnames =
      at::namedinference::compute_matmul_outnames(tensor1, tensor2);

  auto result = matmul_opt_npu_opapi(c10::nullopt, tensor1, tensor2);
  at::namedinference::propagate_names_if_nonempty(result, maybe_outnames);
  return result;
}

at::Tensor &NPUNativeOpApiFunctions::matmul_out(const at::Tensor &tensor1,
                                                const at::Tensor &tensor2,
                                                at::Tensor &result) {
  auto maybe_outnames =
      at::namedinference::compute_matmul_outnames(tensor1, tensor2);

  matmul_opt_npu_opapi(c10::optional<at::Tensor>(result), tensor1, tensor2);
  at::namedinference::propagate_names_if_nonempty(result, maybe_outnames);
  return result;
}

std::tuple<at::Tensor, at::Tensor> NPUNativeFunctions::npu_matmul_backward(
    const at::Tensor &grad, const at::Tensor &self, const at::Tensor &other,
    std::array<bool, 2> grad_input_mask) {
  if (!grad.defined()) {
    return std::make_tuple(at::Tensor(), at::Tensor());
  }

  at::Tensor grad_self, grad_other;
  if (!grad_input_mask[0] && !grad_input_mask[1]) {
    return std::make_tuple(grad_self, grad_other);
  }

  auto mat1 = self;
  auto mat2 = other;
  auto dimTensor1 = self.dim();
  auto dimTensor2 = other.dim();

  std::vector<int64_t> newShape(grad.sizes().begin(), grad.sizes().end());

  // unsqueese mat1 & mat2
  if (dimTensor1 == 1 && dimTensor2 == 1) {
    mat1 = self.view({1, self.size(0)});
    mat2 = other.view({other.size(0), 1});
    newShape = {1, 1};

    // unsqueese mat1
  } else if (dimTensor1 == 1 && dimTensor2 > 1) {
    mat1 = self.view({1, self.size(0)});
    newShape.insert(newShape.begin() + newShape.size() - 1, 1);

    // unsqueese mat2
  } else if (dimTensor1 > 1 && dimTensor2 == 1) {
    mat2 = other.view({other.size(0), 1});
    newShape.insert(newShape.end(), 1);

    // no need view change
  } else if (dimTensor1 > 1 && dimTensor2 > 1) {
    // do nothing

  } else {
    std::cout << "ERROR dims: "
              << "(" << dimTensor1 << ", " << dimTensor2 << ")" << std::endl;
  }

  // backward input 0
  if (grad_input_mask[0]) {
    grad_self = NPUNativeOpApiFunctions::matmul(grad.view(newShape),
                                                mat2.transpose(-2, -1));
  }

  // backward input 1
  if (grad_input_mask[1]) {
    grad_other = NPUNativeOpApiFunctions::matmul(mat1.transpose(-2, -1),
                                                 grad.view(newShape));
    if (grad_other.size(-1) == 1 && other.dim() == 1) {
      grad_other = grad_other.squeeze(-1);
    }
  }

  return std::make_tuple(grad_self, grad_other);
}

} // namespace native
} // namespace at_npu
