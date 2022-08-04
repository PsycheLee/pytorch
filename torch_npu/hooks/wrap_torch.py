# Copyright (c) 2020 Huawei Technologies Co., Ltd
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
from .module import HOOKModule

__all__ = ["wrap_torch_dirs_and_bind"]

_torch_dirs = ['relu', 'add', 'sub', 'sin', 'conv2d', 'sum', 'batch_norm']

class HOOKTorchOP(object):
    pass

class TorchOPTemplate(HOOKModule):
    
    def __init__(self, op_name):
        self.op_name_ = op_name
        self.prefix_op_name_ = str("torch_") + str(op_name) + str("_")
        super().__init__()

    def forward(self, *args, **kwargs):
        return getattr(torch._C._VariableFunctionsClass, str(self.op_name_))(*args, **kwargs)

def wrap_torch_op(op_name):
    def torch_op_template(*args, **kwargs):
        return TorchOPTemplate(op_name)(*args, **kwargs)
    return torch_op_template

def add_torch_dirs_hook(torch_dirs):
    torch_dirs_dict = {}
    for op_name in torch_dirs:
        assert op_name not in torch_dirs_dict.keys()
        torch_dirs_dict[op_name] = wrap_torch_op(op_name)
    return torch_dirs_dict

def wrap_torch_dirs_and_bind():
    global _torch_dirs
    torch_dirs_dict_ = add_torch_dirs_hook(_torch_dirs)
    for key, value in torch_dirs_dict_.items():
        setattr(HOOKTorchOP, "wrap_" + str(key), value)

