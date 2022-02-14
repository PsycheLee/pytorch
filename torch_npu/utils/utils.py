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

import copy
import os

class DataWrapper(object):
    """Utility class to wrap data structures to be sent to device."""

    def __init__(self):
        pass

    def get_tensors(self):
        """Returns the list of CPU tensors which must be sent to device."""
        raise NotImplementedError('The method is missing an implementation')

    def from_tensors(self, tensors):
        """Build an instance of the wrapped object given the input tensors.

        The number of tensors is the same as the ones returned by the
        `get_tensors()` API, and `tensors[i]` is the device copy of
        `get_tensors()[i]`.

        Returns:
            The unwrapped instance of the object with tensors on device.
        """
        raise NotImplementedError('The method is missing an implementation')


def _for_each_instance(value, select_fn, fn, seen):
    if id(value) in seen:
        return
    seen.add(id(value))
    if select_fn(value):
        fn(value)
    elif isinstance(value, dict):
        for k, v in value.items():
            _for_each_instance(k, select_fn, fn, seen)
            _for_each_instance(v, select_fn, fn, seen)
    elif isinstance(value, (list, tuple, set)):
        for x in value:
            _for_each_instance(x, select_fn, fn, seen)
    elif isinstance(value, DataWrapper):
        for x in value.get_tensors():
            _for_each_instance(x, select_fn, fn, seen)
    elif hasattr(value, '__dict__'):
        for k in value.__dict__.keys():
            _for_each_instance(value.__dict__[k], select_fn, fn, seen)


def for_each_instance(value, select_fn, fn):
    seen = set()
    _for_each_instance(value, select_fn, fn, seen)


def _for_each_instance_rewrite(value, select_fn, fn, rwmap):
    rvalue = rwmap.get(id(value), None)
    if rvalue is not None:
        return rvalue
    result = value
    if select_fn(value):
        result = fn(value)
        rwmap[id(value)] = result
    elif isinstance(value, dict):
        result = dict()
        rwmap[id(value)] = result
        for k, v in value.items():
            k = _for_each_instance_rewrite(k, select_fn, fn, rwmap)
            result[k] = _for_each_instance_rewrite(v, select_fn, fn, rwmap)
    elif isinstance(value, set):
        result = set()
        rwmap[id(value)] = result
        for x in value:
            result.add(_for_each_instance_rewrite(x, select_fn, fn, rwmap))
    elif isinstance(value, (list, tuple)):
        # We transform tuples to lists here, as we need to set the object mapping
        # before calling into the recursion. This code might break if user code
        # expects a tuple.
        result = list()
        rwmap[id(value)] = result
        for x in value:
            result.append(_for_each_instance_rewrite(x, select_fn, fn, rwmap))
    elif isinstance(value, DataWrapper):
        new_tensors = []
        for x in value.get_tensors():
            new_tensors.append(_for_each_instance_rewrite(x, select_fn, fn, rwmap))
        result = value.from_tensors(new_tensors)
        rwmap[id(value)] = result
    elif hasattr(value, '__dict__'):
        result = copy.copy(value)
        rwmap[id(value)] = result
        for k in result.__dict__.keys():
            v = _for_each_instance_rewrite(result.__dict__[k], select_fn, fn, rwmap)
            result.__dict__[k] = v
    else:
        rwmap[id(value)] = result
    return result


def for_each_instance_rewrite(value, select_fn, fn):
    rwmap = dict()
    return _for_each_instance_rewrite(value, select_fn, fn, rwmap)