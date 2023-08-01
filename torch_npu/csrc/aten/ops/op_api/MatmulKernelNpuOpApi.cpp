// Copyright (c) 2023 Huawei Technologies Co., Ltd
// Copyright (c) 2019, Facebook CORPORATION.
// All rights reserved.
//
// Licensed under the BSD 3-Clause License (the "License");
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

#include <torch/csrc/autograd/custom_function.h>

#include "torch_npu/csrc/aten/NPUNativeOpApiFunctions.h"
#include "torch_npu/csrc/aten/ops/op_api/op_api_common.h"
#include "torch_npu/csrc/framework/utils/OpAdapter.h"

#include <iostream>

namespace at_npu {
namespace native {

using namespace std;

const int8_t ALLOW_FP32_DOWN_PRECISION = 1;
const int8_t KEEP_DTYPE = 0;

using torch::autograd::AutogradContext;
using torch::autograd::Function;
using tensor_list = std::vector<at::Tensor>;

static c10::SmallVector<int64_t, SIZE>
get_output_size(const at::Tensor &tensor1, const at::Tensor &tensor2) {
  c10::SmallVector<int64_t, SIZE> output_size;
  auto dim_tensor1 = tensor1.dim();
  auto dim_tensor2 = tensor2.dim();

  TORCH_CHECK(dim_tensor1 > 0 && dim_tensor2 > 0,
              "matmul got error dimentions: ", "(", dim_tensor1, ", ",
              dim_tensor2, ")");

  if (dim_tensor1 == 1 && dim_tensor2 == 1) {
    output_size = {};

  } else if (dim_tensor1 == 2 && dim_tensor2 == 1) {
    output_size = {tensor1.size(0)};

  } else if (dim_tensor1 == 1 && dim_tensor2 == 2) {
    output_size = {tensor2.size(1)};

  } else if (dim_tensor1 == 2 && dim_tensor2 == 2) {
    output_size = {tensor1.size(0), tensor2.size(1)};

  } else if (dim_tensor1 >= 3 && (dim_tensor2 == 1 || dim_tensor2 == 2)) {
    // t1:(N, n, m) * t2:(m, p)
    auto size1 = tensor1.sizes();
    auto tmp = c10::SmallVector<int64_t, SIZE>{tensor2.size(0), 1};
    auto size2 = dim_tensor2 == 1 ? tmp : tensor2.sizes();
    output_size.insert(output_size.end(), size1.begin(), size1.end() - 1);
    if (dim_tensor2 > 1) {
      output_size.push_back(size2[dim_tensor2 - 1]);
    }

  } else if ((dim_tensor1 == 1 || dim_tensor1 == 2) && dim_tensor2 >= 3) {
    auto tmp = c10::SmallVector<int64_t, SIZE>{1, tensor1.size(0)};
    auto size1 = dim_tensor1 == 1 ? tmp : tensor1.sizes();
    auto size2 = tensor2.sizes();
    output_size.insert(output_size.end(), size2.begin(), size2.end() - 2);
    if (dim_tensor1 > 1) {
      output_size.push_back(size1[0]);
    }
    output_size.push_back(size2[dim_tensor2 - 1]);

  } else if (dim_tensor1 >= 3 && dim_tensor2 >= 3) {
    // t1:(b1, n, m1) * t2:(x2, m2, p)
    int64_t n = tensor1.size(-2);
    at::IntArrayRef batch_tensor1(tensor1.sizes().data(), dim_tensor1 - 2);
    int64_t p = tensor2.size(-1);
    at::IntArrayRef batch_tensor2(tensor2.sizes().data(), dim_tensor2 - 2);
    std::vector<int64_t> expand_batch_portion =
        at::infer_size(batch_tensor1, batch_tensor2);
    c10::SmallVector<int64_t, SIZE> output_expand_size(expand_batch_portion);
    output_expand_size.insert(output_expand_size.end(), {n, p});
    output_size = output_expand_size;

  } else {
    TORCH_CHECK(false, "matmul got error sizes: ", "(", dim_tensor1, ", ",
                dim_tensor2, ")");
  }

  return output_size;
}

static void matmul_caculate_npu(at::Tensor &out, const at::Tensor &self,
                                const at::Tensor &mat2) {

  cout << "wwwww matmul_caculate_npu "
       << " self.sizes(): " << self.sizes() << " mat2.sizes(): " << mat2.sizes()
       << endl;

  // allow dicrease precision
  int8_t cube_math_type = ALLOW_FP32_DOWN_PRECISION;
  EXEC_NPU_CMD(aclnnMatmul, self, mat2, out, cube_math_type);
  return;
}

static at::Tensor matmul_forward(const at::Tensor &self,
                                 const at::Tensor &mat2) {

  cout << "wwwww matmul_forward "
       << " self.sizes(): " << self.sizes() << " mat2.sizes(): " << mat2.sizes()
       << endl;

  at::NoNamesGuard guard;
  auto output_size = get_output_size(self, mat2);
  auto out =
      OpPreparation::ApplyTensorWithoutFormat(output_size, self.options());
  matmul_caculate_npu(out, self, mat2);
  return out;
}

// at::Tensor select_aligned_batch(const at::Tensor &align,
//                                 const at::Tensor &fullsize) {

//   auto align_dim = align.dim();
//   auto fullsize_dim = fullsize.dim();
//   cout << "wwwww "
//        << "select_aligned_batch align_dim: " << align_dim
//        << " fullsize_dim: " << fullsize_dim << endl;

//   at::Tensor selected = fullsize;
//   return selected;
//   // while(selected.dim()>2 && selected.size(0)==1){
//   //   selected=selected.squeeze(0);
//   // }
//   if (fullsize_dim > align_dim) {
//     std::vector<int64_t> slelect_shape(fullsize.sizes().begin() +
//     fullsize_dim -
//                                            align_dim,
//                                        fullsize.sizes().end());
//     slelect_shape.insert(slelect_shape.begin(), -1);
//     for (int i = 0; i < slelect_shape.size(); i++) {
//       cout << "wwwww select_aligned_batch "
//            << "slelect_shape[i]: " << slelect_shape[i] << endl;
//     }
//     selected = fullsize.view(slelect_shape).select(0, 0);
//   }

//   cout << "wwwww select_aligned_batch "
//        << " fullsize.sizes(): " << fullsize.sizes()
//        << " selected.sizes(): " << selected.sizes() << endl;
//   return selected;
// }

at::Tensor bmm_mat1_backward(const at::Tensor self, const at::Tensor other,
                             const at::Tensor grad_fullsize) {
  /*mat1_grad = grad * mat2^T*/
  at::Tensor mat1 = self;
  at::Tensor mat2 = other;
  at::Tensor grad = grad_fullsize;
  cout << "wwwww "
       << "backward_1 " << endl;
  // auto mat1_grad = OpPreparation::ApplyTensorWithoutFormat(mat1);
  //  auto grad_select = select_aligned_batch(mat1_grad, grad);
  //  auto mat2_select = select_aligned_batch(mat1_grad, mat2);

  // // cout << "wwwww matmul_mat1_backward_npu "
  // //      << " mat2.sizes(): " << mat2.sizes()
  // //      << " mat2_select.sizes(): " << mat2_select.sizes()
  // //      << " grad.sizes(): " << grad.sizes()
  // //      << " grad_select.sizes(): " << grad_select.sizes() << endl;

  at::Tensor output;
  // if(mat2.dim()==2&&mat1.dim()>2){
  //   output=OpPreparation::ApplyTensorWithoutFormat(mat1.select(-2,0).unsqueeze(0));
  //   matmul_caculate_npu(output, grad.select(-2,0), mat2.transpose(-2, -1));
  // }else{
  mat2 = mat2.transpose(-2, -1);
  auto output_size = get_output_size(grad, mat2);
  output = OpPreparation::ApplyTensorWithoutFormat(output_size, mat1.options());
  matmul_caculate_npu(output, grad, mat2);
  //}

  return output;
  // return mat1_grad;
}

at::Tensor bmm_mat2_backward(const at::Tensor self, const at::Tensor other,
                             const at::Tensor grad_fullsize) {
  /*mat2_grad = mat1^T * grad*/
  at::Tensor mat1 = self;
  at::Tensor mat2 = other;
  at::Tensor mat2 = grad_fullsize;
  cout << "wwwww "
       << "backward_2" << endl;
  // auto mat2_grad = OpPreparation::ApplyTensorWithoutFormat(mat2);
  // auto grad_select = select_aligned_batch(mat2_grad, grad);
  // auto mat1_select = select_aligned_batch(mat2_grad, mat1);

  // cout << "wwwww matmul_mat2_backward_npu "
  //      << " mat1.sizes(): " << mat1.sizes()
  //      << " mat1_select.sizes(): " << mat1_select.sizes()
  //      << " grad.sizes(): " << grad.sizes()
  //      << " grad_select.sizes(): " << grad_select.sizes() << endl;

  at::Tensor output;
  if (mat2.dim() == 2 && mat1.dim() > 2) {
    output = OpPreparation::ApplyTensorWithoutFormat(mat2);
    c10::SmallVector<int64_t, SIZE> new_size1 = {-1, mat1.size{-2},
                                                 mat1.size{-1}};
    mat1 = mat1.view(new_size1).select(0, 0).transpose(-2, -1);
    c10::SmallVector<int64_t, SIZE> new_size2 = {-1, grad.size{-2},
                                                 grad.size{-1}};
    grad = grad.view(new_size2).select(0, 0);
    matmul_caculate_npu(output, mat1, grad);
  } else {
    mat1 = mat1.transpose(-2, -1);
    auto output_size = get_output_size(mat1, grad);
    output =
        OpPreparation::ApplyTensorWithoutFormat(output_size, mat2.options());
    matmul_caculate_npu(output, mat1, grad);
  }

  return output;
  // return mat2_grad;
}

/*mat1_grad = grad * mat2^T*/
/*mat2_grad = mat1^T * grad*/
std::tuple<at::Tensor, at::Tensor> matmul_backward(const at::Tensor &grad,
                                                   const at::Tensor &self,
                                                   const at::Tensor &other) {

  cout << "wwwww "
       << " matmul_backward grad.sizes(): " << grad.sizes() << endl;

  if (!grad.defined()) {
    return std::make_tuple(at::Tensor(), at::Tensor());
  }

  /* 1. expend as bmm */
  auto mat1 = self;
  auto mat2 = other;
  auto grad_fullsize = grad;
  // unsqueese mat1
  if (self.dim() == 1) {
    mat1 = self.unsqueeze(0);
    grad_fullsize = grad_fullsize.unsqueeze(-2);
  }

  // unsqueese mat2
  if (other.dim() == 1) {
    mat2 = other.unsqueeze(-1);
    grad_fullsize = grad_fullsize.unsqueeze(-1);
  }

  cout << "wwwww "
       << " mat1.sizes(): " << mat1.sizes() << " mat2.sizes(): " << mat2.sizes()
       << " grad_fullsize.sizes(): " << grad_fullsize.sizes() << endl;

  /* 2. compute as bmm */
  auto mat1_grad = bmm_mat1_backward(mat1, mat2, grad_fullsize);
  auto mat2_grad = bmm_mat2_backward(mat1, mat2, grad_fullsize);

  // /* 3. view as original shape */
  // auto self_grad = mat1_grad.view(self.sizes());
  // auto other_grad = mat2_grad.view(other.sizes());

  // cout << "wwwww "
  //      << " self_grad.sizes(): " << self_grad.sizes()
  //      << " other_grad.sizes(): " << other_grad.sizes() << endl;

  return std::make_tuple(mat1_grad, mat2_grad);
}

class NPUMatmulOpApiFunction
    : public torch::autograd::Function<NPUMatmulOpApiFunction> {
public:
  static at::Tensor forward(AutogradContext *ctx, const at::Tensor &self,
                            const at::Tensor &other) {
    at::AutoNonVariableTypeMode g;
    ctx->save_for_backward({self, other});

    cout << "wwwww "
         << "forward: " << endl;

    auto result = matmul_forward(self, other);
    return result;
  }

  static tensor_list backward(AutogradContext *ctx, tensor_list grad_outputs) {
    auto saved = ctx->get_saved_variables();
    auto self = saved[0];
    auto other = saved[1];

    cout << "wwwww "
         << "backward: " << endl;

    auto grads = matmul_backward(grad_outputs[0], self, other);
    tensor_list output = {std::get<0>(grads), std::get<1>(grads)};

    return output;
  }
};

at::Tensor NPUNativeOpApiFunctions::matmul(const at::Tensor &tensor1,
                                           const at::Tensor &tensor2) {
  DO_COMPATIBILITY(aclnnMatmul, NPUNativeFunctions::matmul(tensor1, tensor2));
  auto maybe_outnames =
      at::namedinference::compute_matmul_outnames(tensor1, tensor2);
  auto result = NPUMatmulOpApiFunction::apply(tensor1, tensor2);
  at::namedinference::propagate_names_if_nonempty(result, maybe_outnames);
  return result;
}

at::Tensor &NPUNativeOpApiFunctions::matmul_out(const at::Tensor &tensor1,
                                                const at::Tensor &tensor2,
                                                at::Tensor &result) {
  DO_COMPATIBILITY(aclnnMatmul,
                   NPUNativeFunctions::matmul_out(tensor1, tensor2, result));
  auto maybe_outnames =
      at::namedinference::compute_matmul_outnames(tensor1, tensor2);
  // matmul_out don't support
  auto output_size = get_output_size(tensor1, tensor2);
  OpPreparation::CheckOut({tensor1, tensor2}, result, tensor1, output_size);
  matmul_caculate_npu(result, tensor1, tensor2);
  at::namedinference::propagate_names_if_nonempty(result, maybe_outnames);
  return result;
}

} // namespace native
} // namespace at_npu