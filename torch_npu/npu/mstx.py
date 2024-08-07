# Copyright (c) 2024, Huawei Technologies.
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
import torch_npu._C
from torch_npu._C._mstx import (_range_start, _range_end, _mark)

__all__ = ["mstx", "range_start", "range_end", "mark", "mstx_range"]


class mstx:
    def mark(self, message:str = ""):
        torch_npu._C._mark(message)


def range_start(msg: str = "", stream=None) -> int:
    return _range_start(msg, stream)


def range_end(range_id: int):
    _range_end(range_id)


def mark(msg: str = "", stream=None):
    _mark(msg, stream)


def mstx_range(msg: str = "", stream=None):
    def wrapper(func):
        def inner(*args, **kargs):
            range_id = range_start(msg, stream)
            func(*args, **kargs)
            range_end(range_id)
        return inner
    return wrapper