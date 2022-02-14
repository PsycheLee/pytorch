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

from __future__ import division
from __future__ import print_function

import os
import shutil
import collections
import threading

import torch
import torch_npu
import torch.nn.functional as F
import torch_npu.utils.utils as nu
from torch_npu.npu.utils import _get_device_index


class DeviceContext(object):

    def __init__(self, device):
        self.device = device

def is_npu_tensor(tensor):
    return tensor.device.type == 'npu'


class ToNpuTensorArena(object):

    def __init__(self, convert_fn, select_fn):
        self._convert_fn = convert_fn
        self._select_fn = select_fn
        self._tensors = []

    def _add(self, tensor):
        self._tensors.append(tensor)

    def _convert(self):
        self._index = 0
        if self._tensors:
            self._converted_tensors = self._convert_fn(self._tensors)
        else:
            self._converted_tensors = []

    def _get_converted_tensor(self):
        assert self._index < len(self._converted_tensors)
        new_tensor = self._converted_tensors[self._index]
        self._index += 1
        return new_tensor

    def _collect_tensors(self, inputs):

        def collect_fn(value):
            self._add(value)

        nu.for_each_instance(inputs, lambda x: self._select_fn(x), collect_fn)

    def _replace_tensors(self, inputs):

        def convert_fn(value):
            return self._get_converted_tensor()

        return nu.for_each_instance_rewrite(inputs, lambda x: self._select_fn(x),
                                            convert_fn)

    def transform(self, inputs):
        self._tensors = []
        self._collect_tensors(inputs)
        self._convert()
        return self._replace_tensors(inputs)


class TensorReference(object):

    def __init__(self, tid):
        self.tid = tid


def _get_tensors_folder(path):
    return path + '.tensors'


def _get_tensor_file(path, tid):
    return os.path.join(path, 'tensor_{}.pt'.format(tid))


def _rewrite_data(path, data):

    def convert_fn(tensors):
        rewritten_tensors = []
        for i, t in enumerate(tensors):
            torch.save(t.cpu(), _get_tensor_file(path, i))
            rewritten_tensors.append(TensorReference(i))
        return rewritten_tensors

    def select_fn(v):
        return type(v) == torch.Tensor and is_npu_tensor(v)

    if os.path.isdir(path):
        shutil.rmtree(path)
    os.mkdir(path)
    return ToNpuTensorArena(convert_fn, select_fn).transform(data)


def save(data, path):
    """Saves the input data into a file.

    The saved data is transferred to PyTorch CPU device before being saved, so a
    following `torch.load()` will load CPU data.
    Care must be taken when working with views. Instead of saving views it's
    recommended that you recreate them after the tensors have been loaded and
    moved to their destination device(s).

    Args:
    data: The input data to be saved. Any nested combination of Python objects
        (list, tuples, sets, dicts, ...).
    path: The destination file for the data saving operation. all the writes from 
    the same host will override each other.
    """

    ref_data = _rewrite_data(_get_tensors_folder(path), data)
    torch.save(ref_data, path)


def load(path):
    """Loads data previously saved with the `save()` API.

    Args:
    path (str): The path passed to the `save()` API.
    Returns:
    The loaded data.
    """
    ref_data = torch.load(path)
    tensor_folder = _get_tensors_folder(path)

    def convert_fn(tensors):
        rewritten_tensors = []
        for t in tensors:
            rewritten_tensors.append(
                torch.load(_get_tensor_file(tensor_folder, t.tid)))
        return rewritten_tensors

    def select_fn(v):
        return type(v) == TensorReference

    return ToNpuTensorArena(convert_fn, select_fn).transform(ref_data)
