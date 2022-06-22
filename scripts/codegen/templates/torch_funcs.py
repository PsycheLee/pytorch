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
import torch_npu
from torch_npu.utils.tensor_methods import parse_args_for_torch_device


def _tensor(self, *args, **kwargs):
    args, kwargs = parse_args_for_torch_device(self, args, kwargs)
    return torch_npu.tensor(self, *args, **kwargs)


def _full(self, *args, **kwargs):
    args, kwargs = parse_args_for_torch_device(self, args, kwargs)
    return torch_npu.full(self, *args, **kwargs)


def _randint(self, *args, **kwargs):
    args, kwargs = parse_args_for_torch_device(self, args, kwargs)
    return torch_npu.randint(self, *args, **kwargs)


def _range(self, *args, **kwargs):
    args, kwargs = parse_args_for_torch_device(self, args, kwargs)
    return torch_npu.range(self, *args, **kwargs)


def _arange(self, *args, **kwargs):
    args, kwargs = parse_args_for_torch_device(self, args, kwargs)
    return torch_npu.arange(self, *args, **kwargs)


def _empty_with_format(self, *args, **kwargs):
    args, kwargs = parse_args_for_torch_device(self, args, kwargs)
    return torch_npu.empty_with_format(self, *args, **kwargs)


def jit_script(obj, optimize=None, _frames_up=0, _rcb=None):
    # (Ascend) Disable extension of torch.jit.script
    return obj


${device_methods_def_py_dispatch}

def add_torch_funcs():
    torch.device = torch_npu.new_device
    torch.tensor = _tensor
    torch.full = _full
    torch.randint = _randint
    torch.range = _range
    torch.arange = _arange
    torch.empty_with_format = _empty_with_format
    torch.jit.script = jit_script

${device_methods_def_py}