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
using namespace torch::autograd;

std::tuple<at::Tensor&, at::Tensor&> giou_backward_inner_out_npu(
    at::Tensor& dbboxes,
    at::Tensor& dgtboxes,
    const at::Tensor& grad,
    const at::Tensor& bboxes,
    const at::Tensor& gtboxes,
    bool trans,
    bool is_cross,
    int64_t mode){
  string mode_str = mode == 1 ? "iof" : "iou";

  OpCommand cmd;
  cmd.Name("GIoUGrad")
      .Input(grad)
      .Input(bboxes)
      .Input(gtboxes)
      .Output(dbboxes)
      .Output(dgtboxes)
      .Attr("trans", trans)
      .Attr("is_cross", is_cross)
      .Attr("mode", mode_str)
      .Run();
  return std::tie(dbboxes, dgtboxes);
}

std::tuple<at::Tensor, at::Tensor> npu_giou_backward(
    const at::Tensor& grad,
    const at::Tensor& bboxes,
    const at::Tensor& gtboxes,
    bool trans,
    bool is_cross,
    int64_t mode){
  TORCH_CHECK(trans && !is_cross &&  mode == 0,
      "giou backward only support trans==True, ",
      "is_cross==False, ",
      "mode==0('iou') current version ",
      "if you need to back propagation, ",
      "please ensure your parameter is correct!");
  // Op need form of [n] grad
  // Note: temp avoid! it'll be remove while op deal with fp16 issue!
  at::Tensor gradCp = at::squeeze(grad, 0);
  if(gradCp.scalar_type() == at::kHalf){
    gradCp = gradCp.npu_dtype_cast(at::kFloat);
  }
  at::Tensor bboxesCp = bboxes;
  if(bboxesCp.scalar_type() == at::kHalf){
    bboxesCp = bboxesCp.npu_dtype_cast(at::kFloat);
  }
  at::Tensor gtboxesCp = gtboxes;
  if(gtboxesCp.scalar_type() == at::kHalf){
    gtboxesCp = gtboxesCp.npu_dtype_cast(at::kFloat);
  }
  at::Tensor dbboxes = OpPreparation::ApplyTensor(bboxesCp);
  at::Tensor dgtboxes = OpPreparation::ApplyTensor(gtboxesCp);

  giou_backward_inner_out_npu(dbboxes, dgtboxes, gradCp, bboxesCp, gtboxesCp, trans, is_cross, mode);
  if(bboxes.scalar_type() == at::kHalf || gtboxes.scalar_type() == at::kHalf){
    dbboxes = dbboxes.npu_dtype_cast(at::kHalf);
    dgtboxes = dgtboxes.npu_dtype_cast(at::kHalf);
  }
  return std::tie(dbboxes, dgtboxes);
}

class NPUGiouFunction : public torch::autograd::Function<NPUGiouFunction> {
public:
  static at::Tensor forward(AutogradContext *ctx,
    const at::Tensor& self,
    const at::Tensor& gtboxes,
    bool trans,
    bool is_cross,
    int64_t mode) {
    ctx->saved_data["trans"] = trans;
    ctx->saved_data["is_cross"] = is_cross;
    ctx->saved_data["mode"] = mode;
    at::AutoNonVariableTypeMode g;
    ctx->save_for_backward({self, gtboxes});
    return NPUNativeFunctions::npu_giou(self, gtboxes, trans, is_cross, mode);
  }

  static tensor_list backward(AutogradContext *ctx,
    tensor_list grad_outputs) {
    auto trans = ctx->saved_data["trans"].toBool();
    auto is_cross = ctx->saved_data["is_cross"].toBool();
    auto mode = ctx->saved_data["mode"].toInt();
    auto saved = ctx->get_saved_variables();
    auto bboxes = saved[0];
    auto gtboxes = saved[1];

    tuple<at::Tensor, at::Tensor> result = NPUNativeFunctions::giou_backward_npu(grad_outputs[0], bboxes, gtboxes, trans, is_cross, mode);

    tensor_list output = {std::get<0>(result),
        std::get<1>(result),
        at::Tensor(),
        at::Tensor(),
        at::Tensor()};
    return output;
  }
};

at::Tensor NPUNativeFunctions::npu_giou(const at::Tensor& self,
    const at::Tensor& gtboxes,
    bool trans,
    bool is_cross,
    int64_t mode) {
  return NPUGiouFunction::apply(self, gtboxes, trans, is_cross, mode);
}

} // namespace native
} // namespace at
