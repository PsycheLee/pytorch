# Pytorch毕昇C++算子开发指南
-   [简介](#简介md)
-   [环境准备](#环境准备md)
-   [relu算子](#relu算子md)
-   [relu算子安装代码](#relu算子安装代码md)
-   [relu算子单元测试代码](#relu算子单元测试代码md)
-   [relu算子训练测试代码](#relu算子训练测试代码md)
-   [FQA](#FQAmd)
    -   [python relu_bisheng_setup.py install失败](#python-relu_bisheng_setup.py-install失败md)
    -   [python test_relu_bisheng.py失败](#python-test_relu_bisheng.py失败md)

<h2 id="简介md">简介</h2>
为了实现PyTorch深度学习框架在昇腾AI处理器上运行，可以将框架算子用毕昇C++自定义开发。
<h2 id="环境准备md">环境准备</h2>

-   安装PyTorch，参考PyTorch安装指南

-   安装毕昇C++到/opt/BiShengCpp，export BISHENGCPP_ROOT=/opt/BiShengCPP

-   source env.sh

env.sh
```
CANN_INSTALL_PATH_CONF='/etc/Ascend/ascend_cann_install.info'
if [ -f $CANN_INSTALL_PATH_CONF ]; then
  DEFAULT_CANN_INSTALL_PATH=$(cat $CANN_INSTALL_PATH_CONF | grep Install_Path | cut -d "=" -f 2)
else
  DEFAULT_CANN_INSTALL_PATH="/usr/local/Ascend/"
fi
CANN_INSTALL_PATH=${1:-${DEFAULT_CANN_INSTALL_PATH}}
echo "CANN_INSTALL_PATH=$CANN_INSTALL_PATH"
if [ -d ${CANN_INSTALL_PATH}/ascend-toolkit/latest ];then
  source ${CANN_INSTALL_PATH}/ascend-toolkit/set_env.sh
else
  source ${CANN_INSTALL_PATH}/nnae/set_env.sh
fi

export TASK_QUEUE_ENABLE=0

export LD_LIBRARY_PATH=${BISHENGCPP_ROOT}/lib:$LD_LIBRARY_PATH
```

<h2 id="relu算子md">relu算子</h2>
relu_bisheng.cpp

```
#include <acl/acl.h>
#include <sycl/sycl.hpp>
#include <torch/extension.h>
#include <torch_npu/csrc/aten/NPUNativeFunctions.h>
#include <torch_npu/csrc/core/npu/NPUStream.h>

int call_count = 0;

using namespace at;
using namespace sycl;
using namespace sycl::access;
template <typename T>
using LocalAccessor = accessor<T, 1, mode::read_write, target::local>;

template <typename T, int num_cores, typename kernel_name>
void kernel_relu(queue &Q, const T *in, T *out, size_t length) {
  const size_t num_accessor = 2;
  const size_t ub_load = 256 * 1024 / (sizeof(T) * num_accessor);
  const size_t times = length / ub_load;
  size_t inner_length;
  for (size_t n = 0; n <= times; ++n) {
    if (length >= ub_load) {
      inner_length = ub_load;
      length -= ub_load;
    } else {
      inner_length = length;
    }
    Q.submit([&](handler &cgh) {
      LocalAccessor<T> localAcc_in(inner_length, cgh);
      LocalAccessor<T> localAcc_out(inner_length, cgh);
      cgh.parallel_for_work_group<kernel_name>(
          sycl::range<1>{num_cores}, [=](group<1> grp) {
            const auto gid = grp.get_id(0);
            const auto idx_base = gid * inner_length;
            [[loop::parallel]] for (size_t i = 0; i < inner_length; ++i) {
              localAcc_in[i] = in[i + idx_base + n * ub_load];
              localAcc_out[i] = localAcc_in[i] < 0 ? (T)0 : localAcc_in[i];
              out[i + idx_base + n * ub_load] = localAcc_out[i];
            }
          });
    });
    Q.wait();
  }
}

template <typename T, int num_cores, typename kernel_name>
void kernel_relu_grad(queue &Q, const T *in, const T *grad_output, T *out,
                      size_t length) {
  const size_t num_accessor = 4;
  const size_t UB_LOAD = 256 * 1024 / (sizeof(T) * num_accessor);
  const size_t times = length / UB_LOAD;
  size_t inner_length;
  for (size_t n = 0; n <= times; ++n) {
    if (length >= UB_LOAD) {
      inner_length = UB_LOAD;
      length -= UB_LOAD;
    } else {
      inner_length = length;
    }
    Q.submit([&](handler &cgh) {
      LocalAccessor<T> localAcc_in1(inner_length, cgh);
      LocalAccessor<T> localAcc_in2(inner_length, cgh);
      LocalAccessor<T> localAcc_out(inner_length, cgh);
      cgh.parallel_for_work_group<kernel_name>(
          sycl::range<1>{num_cores}, [=](group<1> grp) {
            const auto gid = grp.get_id(0);
            const auto idx_base = gid * inner_length;
            [[loop::parallel]] for (size_t i = 0; i < inner_length; ++i) {
              localAcc_in1[i] = grad_output[i + idx_base + n * UB_LOAD];
              localAcc_in2[i] = in[i + idx_base + n * UB_LOAD] <= 0 ? 0 : 1;
              localAcc_out[i] = localAcc_in1[i] * localAcc_in2[i];
              out[i + idx_base + n * UB_LOAD] = localAcc_out[i];
            }
          });
    });
    Q.wait();
  }
}

template <class T, class kernel_name>
torch::Tensor relu_forward_impl(torch::Tensor self) {
  Tensor result = at::empty(self.sizes(), self.options());
  const T *self_ptr = static_cast<T *>(self.storage().data_ptr().get());
  T *result_ptr = static_cast<T *>(result.storage().data_ptr().get());

  aclrtContext acl_context;
  aclrtGetCurrentContext(&acl_context);
  sycl::context sycl_context =
      sycl::make_context<sycl::backend::cce>(acl_context);
  int device_id = 0;
  aclrtGetDevice(&device_id);
  auto npu_stream = c10_npu::getCurrentNPUStream(device_id);
  auto acl_stream = npu_stream.stream();
  queue Q = sycl::make_queue<sycl::backend::cce>(acl_stream, sycl_context);

  size_t L = result.numel();
  T *input1_d = (T *)self_ptr;
  constexpr size_t nGroup = 1;
  size_t len = L / nGroup;
  kernel_relu<T, nGroup, kernel_name>(Q, input1_d, result_ptr, len);
  return result;
}

torch::Tensor relu_forward(torch::Tensor self) {
  if (at_npu::native::NPUNativeFunctions::check_match(self)) {
    at::Tensor contiguous_self =
        at_npu::native::NPUNativeFunctions::format_contiguous(self);
    self.copy_(contiguous_self);
  }
  if (self.scalar_type() == at::kHalf) {
    return relu_forward_impl<half, class relu_forward_impl_half>(self);
  } else if (self.scalar_type() == at::kFloat) {
    return relu_forward_impl<float, class relu_forward_impl_float>(self);
  } else {
    return relu_forward_impl<int, class relu_forward_impl_int>(self);
  }
}

template <class T, class kernel_name>
torch::Tensor relu_backward_impl(torch::Tensor grad, torch::Tensor self) {
  Tensor result = at::empty(self.sizes(), self.options());
  const T *self_ptr = static_cast<T *>(self.storage().data_ptr().get());
  const T *grad_ptr = static_cast<T *>(grad.storage().data_ptr().get());
  T *result_ptr = static_cast<T *>(result.storage().data_ptr().get());
  size_t L = result.numel();

  aclrtContext acl_context;
  aclrtGetCurrentContext(&acl_context);
  sycl::context sycl_context =
      sycl::make_context<sycl::backend::cce>(acl_context);
  int device_id = 0;
  aclrtGetDevice(&device_id);
  auto npu_stream = c10_npu::getCurrentNPUStream(device_id);
  auto acl_stream = npu_stream.stream();
  queue Q = sycl::make_queue<sycl::backend::cce>(acl_stream, sycl_context);

  T *input1_d = (T *)self_ptr;
  T *grad_output = (T *)grad_ptr;
  constexpr size_t nGroup = 1;
  size_t len = L / nGroup;
  kernel_relu_grad<T, nGroup, kernel_name>(Q, input1_d, grad_output, result_ptr,
                                           len);
  return result;
}

torch::Tensor relu_backward(torch::Tensor grad, torch::Tensor self) {
  at::TensorList inputs = {grad, self};
  at::TensorList outputs;
  at_npu::native::NPUNativeFunctions::check_memory_overlaps(inputs, outputs);

  if (at_npu::native::NPUNativeFunctions::check_match(self)) {
    at::Tensor contiguous_self =
        at_npu::native::NPUNativeFunctions::format_contiguous(self);
    self.copy_(contiguous_self);
  }

  if (self.scalar_type() == at::kHalf) {
    return relu_backward_impl<half, class relu_backward_impl_half>(grad, self);
  } else if (self.scalar_type() == at::kFloat) {
    return relu_backward_impl<float, class relu_backward_impl_float>(grad,
                                                                     self);
  } else {
    return relu_backward_impl<int, class relu_backward_impl_int>(grad, self);
  }
}

PYBIND11_MODULE(relu_bisheng, m) {
  m.def("forward", &relu_forward, "relu forward");
  m.def("backward", &relu_backward, "relu backward");
}

```

<h2 id="relu算子安装代码md">relu算子安装代码</h2>
relu_bisheng_setup.py

```
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension
from torch_npu.utils.cpp_extension import BiShengExtension
setup(
    name='relu_bisheng',
    ext_modules=[
        BiShengExtension(
            name='relu_bisheng',
            sources=['relu_bisheng.cpp']),
    ],
    cmdclass={
        'build_ext': BuildExtension
    })
```
<h2 id="relu算子单元测试代码md">relu算子单元测试代码</h2>
test_relu_bisheng.py

```
# Copyright (c) 2020 Huawei Technologies Co., Ltd
# Copyright (c) 2019, Facebook CORPORATION. 
# All rights reserved.
#
# Licensed under the BSD 3-Clause License  (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# https://opensource.org/licenses/BSD-3-Clause
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import torch
import numpy as np
import time
import torch_npu
import os

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import create_common_tensor

JIT_COMPILE_EXTENSION = True

if JIT_COMPILE_EXTENSION:
    from torch_npu.utils.cpp_extension import load
    relu_bisheng = load(name="relu_bisheng", sources=["./relu_bisheng.cpp"], verbose=1)
else:
    #python relu_bisheng_setup.py install
    #/root/anaconda3/envs/denglian181/lib/python3.7/site-packages/relu_bisheng-0.0.0-py3.7-linux-x86_64.egg
    import relu_bisheng

torch.manual_seed(0)

class ReLUBiShengFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        output = relu_bisheng.forward(input)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        output, *_ = ctx.saved_tensors
        grad_input = relu_bisheng.backward(grad_output, output)
        return grad_input

class BiShengReLU(torch.nn.Module):
    def forward(self, x):
        return ReLUBiShengFunction.apply(x)


class TestRelu(TestCase):
    def cpu_op_back_exec(self, input1):
        w = torch.ones_like(input1)
        input1.requires_grad_(True)
        output = torch.relu(input1)
        output.backward(w)
        res = input1.grad
        res = res.numpy()
        return output.detach().numpy(), res

    def npu_op_back_exec(self, input1):
        w = torch.ones_like(input1)
        input1.requires_grad_(True)
        output = BiShengReLU()(input1)
        output.backward(w)
        output = output.to("cpu")
        res = input1.grad.to("cpu")
        res = res.numpy()
        return output.detach().numpy(), res

    def cpu_inp_op_exec(self, input1):
        output = torch.relu_(input1)
        output = output.numpy()
        return output

    def npu_inp_op_exec(self, input1):
        output = torch.relu_(input1)
        output = output.to("cpu")
        output = output.numpy()
        return output

    def test_relu_shape_format_fp32(self, device='npu'):
        format_list = [-1]
        shape_list = [(1000, 1280), (32, 3, 3), (1024, 464, 7, 7)]
        shape_format = [
            [np.float32, i, j] for i in format_list for j in shape_list
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item, -100, 100)
            if cpu_input1.dtype == torch.float16:
                cpu_input1 = cpu_input1.to(torch.float32)
            cpu_output, cpu_res = self.cpu_op_back_exec(cpu_input1)
            npu_output, npu_res = self.npu_op_back_exec(npu_input1)
            cpu_output = cpu_output.astype(npu_output.dtype)
            cpu_res = cpu_res.astype(npu_res.dtype)
            self.assertRtolEqual(cpu_output, npu_output)
            self.assertRtolEqual(cpu_res, npu_res)


    def test_relu_shape_format_fp16(self, device='npu'):
        format_list = [-1]
        shape_list = [(1000, 1280), (32, 3, 3), (1024, 464, 7, 7)]
        shape_format = [
            [np.float16, i, j] for i in format_list for j in shape_list
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item, -100, 100)
            if cpu_input1.dtype == torch.float16:
                cpu_input1 = cpu_input1.to(torch.float32)
            cpu_output, cpu_res = self.cpu_op_back_exec(cpu_input1)
            npu_output, npu_res = self.npu_op_back_exec(npu_input1)
            cpu_output = cpu_output.astype(npu_output.dtype)
            cpu_res = cpu_res.astype(npu_res.dtype)
            self.assertRtolEqual(cpu_output, npu_output)
            self.assertRtolEqual(cpu_res, npu_res)

    def test_relu_shape_format_fp16_inp(self, device='npu'):
        format_list = [-1]
        shape_list = [(1000, 1280), (32, 3, 3), (1024, 464, 7, 7)]
        shape_format = [
            [np.float16, i, j] for i in format_list for j in shape_list
        ]
        for item in shape_format:
            cpu_input1, npu_input1 = create_common_tensor(item, -100, 100)
            if cpu_input1.dtype == torch.float16:
                cpu_input1 = cpu_input1.to(torch.float32)
            cpu_output = self.cpu_inp_op_exec(cpu_input1)
            npu_output = self.npu_inp_op_exec(npu_input1)
            cpu_output = cpu_output.astype(npu_output.dtype)
            self.assertRtolEqual(cpu_output, npu_output)


if __name__ == "__main__":
    run_tests()
```

<h2 id="relu算子训练测试代码md">relu算子训练测试代码</h2>
nn_train_use_relu_bisheng.py

```
import torch
from torch import nn
import torch_npu
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import ToTensor
JIT_COMPILE_EXTENSION = True
if JIT_COMPILE_EXTENSION:
    from torch_npu.utils.cpp_extension import load
    relu_bisheng = load(name="relu_bisheng", sources=["./relu_bisheng.cpp"], verbose=1)
else:
    #python relu_bisheng_setup.py install
    #/root/anaconda3/envs/denglian181/lib/python3.7/site-packages/relu_bisheng-0.0.0-py3.7-linux-x86_64.egg
    import relu_bisheng

torch.manual_seed(0)

class ReLUPythonFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        output = torch.max(torch.zeros_like(input), input)
        ctx.save_for_backward(output)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        output, *_ = ctx.saved_tensors
        nonzeros = torch.ne(output, 0)
        grad_input = nonzeros * grad_output
        return grad_input, None

class ReLUPython2Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return torch.where(input < 0., torch.zeros_like(input), input)

    @staticmethod
    def backward(ctx, grad_output):
        inp, = ctx.saved_tensors
        return grad_output * torch.where(inp <= 0., torch.zeros_like(inp), torch.ones_like(inp))

class PythonReLU(torch.nn.Module):
    def forward(self, x):
        return ReLUPython2Function.apply(x)

class ReLUBiShengFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        output = relu_bisheng.forward(input)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        output, *_ = ctx.saved_tensors
        grad_input = relu_bisheng.backward(grad_output, output)
        return grad_input


class BiShengReLU(torch.nn.Module):
    def forward(self, x):
        return ReLUBiShengFunction.apply(x)


training_data = datasets.FashionMNIST(
    root="./data",
    train=True,
    download=True,
    transform=ToTensor(),
)

# Download test data from open datasets.
test_data = datasets.FashionMNIST(
    root="./data",
    train=False,
    download=True,
    transform=ToTensor(),
)

batch_size = 64

# Create data loaders.
train_dataloader = DataLoader(training_data, batch_size=batch_size)
test_dataloader = DataLoader(test_data, batch_size=batch_size)

for X, y in test_dataloader:
    print(f"Shape of X [N, C, H, W]: {X.shape}")
    print(f"Shape of y: {y.shape} {y.dtype}")
    break

#device = "cuda" if torch.cuda.is_available() else "cpu"
device = "npu"
print(f"Using {device} device")

# Define model
class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.linear_relu_stack = nn.Sequential(
            nn.Linear(28*28, 512),
            BiShengReLU(),
            nn.Linear(512, 512),
            BiShengReLU(),
            nn.Linear(512, 10)
        )

    def forward(self, x):
        x = self.flatten(x)
        logits = self.linear_relu_stack(x)
        return logits

model = NeuralNetwork().to(device)
print(model)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=1e-3)

def train(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()
    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        # Compute prediction error
        pred = model(X)
        loss = loss_fn(pred, y)

        # Backpropagation
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if batch % 100 == 0:
            loss, current = loss.item(), batch * len(X)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")

def test(dataloader, model, loss_fn):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()
    test_loss, correct = 0, 0
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()
    test_loss /= num_batches
    correct /= size
    print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")

# N = 512
# M = 512
# xxx = torch.randn(N, M).npu()
# print("xxx = " + str(xxx))
# yyy = relu_cpp.forwardEx(xxx)
# print("yyy = " + str(yyy))
# grad = torch.randn(N, M).npu()
# print("grad = " + str(grad))
# zzz = relu_cpp.backwardEx(grad, yyy)
# print("zzz = " + str(zzz))

# sss = grad * torch.where(yyy <= 0., torch.zeros_like(yyy), torch.ones_like(yyy))
# print("sss = " + str(sss))

epochs = 5
for t in range(epochs):
    print(f"Epoch {t+1}\n-------------------------------")
    train(train_dataloader, model, loss_fn, optimizer)
    test(test_dataloader, model, loss_fn)
print("Done!")

```

<h2 id="FAQmd">FAQ</h2>

-   **[python relu_bisheng_setup.py install失败](#python-relu_bisheng_setup.py-install失败md)**  
-   **[python test_relu_bisheng.py失败](#python-test_relu_bisheng.py失败md)**  

<h3 id="python-relu_bisheng_setup.py-install失败md">python relu_bisheng_setup.py install失败</h3>

#### 现象描述

/opt/BiShengCPP/bin/clang: error while loading shared libraries: libtinfo.so.6: cannot open shared object file: No such file or directory


#### 处理方法

复制libtinfo.so.6到 ${BISHENTCPP_ROOT}/lib

```
(denglian111) root@ubuntu:/home/denglian/relu_bisheng# find / -name "libtinfo.so.6"
/root/miniconda3/pkgs/ncurses-6.3-h2f4d8fa_2/lib/libtinfo.so.6
/root/miniconda3/pkgs/ncurses-6.3-h998d150_3/lib/libtinfo.so.6
/root/miniconda3/envs/pt181/lib/libtinfo.so.6
/root/miniconda3/envs/pt111/lib/libtinfo.so.6
/root/miniconda3/envs/denglian111/lib/libtinfo.so.6
/root/miniconda3/lib/libtinfo.so.6
/home/syf/miniconda3/pkgs/ncurses-6.3-h2f4d8fa_2/lib/libtinfo.so.6
/home/syf/miniconda3/pkgs/ncurses-6.3-h998d150_3/lib/libtinfo.so.6
/home/syf/miniconda3/lib/libtinfo.so.6
(denglian111) root@ubuntu:/home/denglian/relu_bisheng# cp /root/miniconda3/lib/libtinfo.so.6 ${BISHENTCPP_ROOT}/lib

```

<h3 id="python-test_relu_bisheng.py失败md">python test_relu_bisheng.py失败</h3>

#### 现象描述

ERROR: setUpClass (__main__.TestRelu)
----------------------------------------------------------------------
Traceback (most recent call last):
  File "/root/miniconda3/envs/denglian111/lib/python3.7/site-packages/torch_npu/testing/testcase.py", line 71, in setUpClass
    self.npu_device = set_npu_device()
  File "/root/miniconda3/envs/denglian111/lib/python3.7/site-packages/torch_npu/testing/common_utils.py", line 83, in set_npu_device
    torch.npu.set_device(npu_device)
  File "/root/miniconda3/envs/denglian111/lib/python3.7/site-packages/torch_npu/npu/utils.py", line 149, in set_device
    torch_npu._C._npu_setDevice(torch.device(device).index)
RuntimeError: Initialize:/home/denglian/pytorch/torch_npu/csrc/core/npu/sys_ctrl/npu_sys_ctrl.cpp:97 NPU error, error code is 507033
EL0003: The argument is invalid.
        Solution: Try again with a valid argument.
        TraceBack (most recent call last):
        Failed to open device, retCode=0x7020014, deviceId=0.[FUNC:Init][FILE:device.cc][LINE:227]
        Check param failed, dev can not be NULL![FUNC:DeviceRetain][FILE:runtime.cc][LINE:2133]
        Check param failed, dev can not be NULL![FUNC:PrimaryContextRetain][FILE:runtime.cc][LINE:1946]
        Check param failed, ctx can not be NULL![FUNC:PrimaryContextRetain][FILE:runtime.cc][LINE:1973]
        Check param failed, context can not be null.[FUNC:NewDevice][FILE:api_impl.cc][LINE:1315]
        new device failed, retCode=0x7010006[FUNC:SetDevice][FILE:api_impl.cc][LINE:1336]
        rtSetDevice execute failed, reason=[device retain error][FUNC:FuncErrorReason][FILE:error_message_manage.cc][LINE:49]
        open device 0 failed, runtime result = 507033.[FUNC:ReportCallError][FILE:log_inner.cpp][LINE:161]
        ctx is NULL![FUNC:GetDevErrMsg][FILE:api_impl.cc][LINE:3490]
        rtGetDevMsg execute failed, reason=[context pointer null][FUNC:FuncErrorReason][FILE:error_message_manage.cc][LINE:49]



#### 处理方法

export SET_NPU_DEVICE=1