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


import warnings
import collections
import torch
import torch_npu


def parse_args_for_torch_device(self, args, kwargs):
    if args:
        args_list = list(args)
        for index, arg in enumerate(args_list):
            if isinstance(arg, tuple) and "type='npu'" in str(arg):
                args_list[index] = torch_npu.new_device(type='xla', index=self.device.index)
                break
        args = tuple(args_list)
    if kwargs and isinstance(kwargs.get("device"), tuple):
        namedtuple_device = kwargs.get("device")
        if "type='npu'" in str(namedtuple_device):
            kwargs['device'] = torch_npu.new_device(type='xla', index=namedtuple_device.index)
    return args, kwargs


warnings.filterwarnings(action="once")
warning_str = "The tensor methods of custom operators would cause performance drop." + \
              " Suggest to use torch.{0} or torch_npu.{0} instead."


def npu_format_cast_(self, format_or_tensor):
    return torch_npu.npu_format_cast_(self, format_or_tensor)


def npu_format_cast(self, format_or_tensor):
    return torch_npu.npu_format_cast(self, format_or_tensor)


def npu_dtype_cast(self, dtype):
    return torch_npu.npu_dtype_cast(self, dtype)


def npu_dtype_cast_(self, other):
    return torch_npu.npu_dtype_cast_(self, other)


def copy_memory_(self, src, non_blocking=False):
    return torch_npu.copy_memory_(self, src, non_blocking)


def one_(self):
    return torch_npu.one_(self)


def npu_confusion_transpose(self, perm, shape, transpose_first):
    return torch_npu.npu_confusion_transpose(self, perm, shape, transpose_first)


def _npu(self, *args, **kwargs):
    return torch_npu._C.npu(self, *args, **kwargs)

@property
def _is_npu(self):
    return torch_npu._C.is_npu(self)


def _type(self, *args, **kwargs):
    return torch_npu._C.type(self, *args, **kwargs)


def _to(self, *args, **kwargs):
    args, kwargs = parse_args_for_torch_device(self, args, kwargs)
    return torch_npu._C.to(self, *args, **kwargs)


def _record_stream(self, *args, **kwargs):
    return torch_npu._C.record_stream(self, *args, **kwargs)


class NpuStorage(object):

    def __init__(self, size):
        self._size = size

    def size(self):
        return self._size


storage_impl = torch.Tensor.storage

def _storage(self):
    if torch_npu._C.is_npu(self):
        return NpuStorage(torch_npu.get_storage_size(self))

    return storage_impl(self)


def _new_empty(self, *args, **kwargs):
    args, kwargs = parse_args_for_torch_device(self, args, kwargs)
    return torch_npu._C.new_empty(self, *args, **kwargs)


def _new_empty_strided(self, *args, **kwargs):
    args, kwargs = parse_args_for_torch_device(self, args, kwargs)
    return torch_npu._C.new_empty_strided(self, *args, **kwargs)


@property
def _device(self):
    if torch_npu._C.is_npu(self):
        device = collections.namedtuple('device', ['type', 'index'])
        return device(type='npu', index=self.get_device())
    return torch.device("cpu")


def add_tensor_methods():
    torch.Tensor.npu_format_cast_ = npu_format_cast_
    torch.Tensor.npu_format_cast = npu_format_cast
    torch.Tensor.npu_dtype_cast = npu_dtype_cast
    torch.Tensor.npu_dtype_cast_ = npu_dtype_cast_
    torch.Tensor.copy_memory_ = copy_memory_
    torch.Tensor.one_ = one_
    torch.Tensor.npu_confusion_transpose = npu_confusion_transpose
    torch.Tensor.npu = _npu
    torch.Tensor.type = _type
    torch.Tensor.to = _to
    torch.Tensor.is_npu = _is_npu
    torch.Tensor.record_stream = _record_stream
    torch.Tensor.storage = _storage
    torch.Tensor.new_empty = _new_empty
    torch.Tensor.new_empty_strided = _new_empty_strided
    torch.Tensor.device = _device