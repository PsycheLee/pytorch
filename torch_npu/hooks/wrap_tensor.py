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

_tensor_exclude_ops = ['__class__', '__delattr__', '__delitem__', '__doc__', '__format__',
                       '__getattribute__', '__init__', '__init_subclass__', '__reduce_ex__',
                       '__setattr__', '__repr__', '__sizeof__', '__str__', '__subclasshook__',
                        'byte', 'char', 'cpu', 'norm', 'lu', '__rtruediv__', '__itruediv__',
                        'align_to', 'grad']


def get_tensor_all_ops():
    global _tensor_exclude_ops
    _tensor_ops = dir(torch._C._TensorBase)

    return set(_tensor_ops) - set(_tensor_exclude_ops)

class HOOKTensor(object):
    pass


class TensorOPTemplate(HOOKModule):
    
    def __init__(self, op_name):
        self.op_name_ = op_name
        self.prefix_op_name_ = "Tensor_" + str(op_name) + "_"
        super().__init__()

    def forward(self, *args, **kwargs):
        return getattr(torch._C._TensorBase, str(self.op_name_))(*args, **kwargs)


def wrap_tensor_op(op_name):
    def tensor_op_template(*args, **kwargs):
        return TensorOPTemplate(op_name)(*args, **kwargs)
    return tensor_op_template


def add_tensor_ops_hook(torch_ops):
    torch_ops_bind_dict = {}
    for op_name in torch_ops:
        torch_ops_bind_dict[op_name] = wrap_tensor_op(op_name)
    return torch_ops_bind_dict


def wrap_tensor_ops_and_bind():
    tensor_ops = get_tensor_all_ops()
    tensor_ops_dict_ = add_tensor_ops_hook(tensor_ops)
    for key, value in tensor_ops_dict_.items():
        setattr(HOOKTensor, "wrap_" + str(key), value)
