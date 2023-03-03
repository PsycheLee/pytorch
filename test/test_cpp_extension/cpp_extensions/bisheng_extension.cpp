// Copyright (c) 2023 Huawei Technologies Co., Ltd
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

#include <torch/extension.h>
#include <torch_npu/csrc/aten/NPUNativeFunctions.h>
#include <torch_npu/csrc/core/NPUBridge.h>

at::Tensor relu_forward(at::Tensor self);
at::Tensor relu_backward(at::Tensor grad, at::Tensor self);

at::Tensor bscpp_add(const at::Tensor &self, const at::Tensor &other);

at::Tensor wrapper_relu_forward(at::Tensor self) {
  static auto warn_once = [](){ 
      std::cout << "Warning: kernel [relu_forward] is written by BiShengCPP." << std::endl;
      return true;
  }();
  auto npu_format = torch_npu::NPUBridge::GetNpuStorageImpl(self)->npu_desc_.npu_format_;
  TORCH_CHECK(self.device().type() == at_npu::key::NativeDeviceType, "self must be a NPU tensor");
  TORCH_CHECK(npu_format == ACL_FORMAT_ND, "self must be a ND tensor");
  auto output = relu_forward(self);
  return output;
}

at::Tensor wrapper_relu_backward(at::Tensor grad, at::Tensor self) {
  static auto warn_once = [](){
      std::cout << "Warning: kernel [relu_backward] is written by BiShengCPP." << std::endl;
      return true;
  }();
  auto npu_format_self = torch_npu::NPUBridge::GetNpuStorageImpl(self)->npu_desc_.npu_format_;
  auto npu_format_grad = torch_npu::NPUBridge::GetNpuStorageImpl(grad)->npu_desc_.npu_format_;
  TORCH_CHECK(npu_format_self == ACL_FORMAT_ND, "self must be a ND tensor");
  TORCH_CHECK(npu_format_grad == ACL_FORMAT_ND, "grad must be a ND tensor");
  TORCH_CHECK(self.device().type() == at_npu::key::NativeDeviceType, "self must be a NPU tensor");
  TORCH_CHECK(grad.device().type() == at_npu::key::NativeDeviceType, "grad must be a NPU tensor");
  auto output = relu_backward(grad, self);
  return output;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("relu_forward", &wrapper_relu_forward, "relu forward");
  m.def("relu_backward", &wrapper_relu_backward, "relu_backward");
  m.def("bscpp_add", &bscpp_add, "relu_backward");
}
