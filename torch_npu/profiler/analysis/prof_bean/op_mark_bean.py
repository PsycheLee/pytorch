# Copyright (c) 2023, Huawei Technologies.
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

import struct
from enum import Enum

from ..profiler_config import ProfilerConfig
from ..prof_common_func.constant import Constant


class OpMarkEnum(Enum):
    START_TIME_NS = 0
    END_TIME_NS = 1
    CORRELATION_ID = 2
    THREAD_ID = 3
    PROCESS_ID = 4


class OpMarkBean:
    TLV_TYPE_DICT = {
        Constant.NAME: 2
    }
    CONSTANT_STRUCT = "<2q3Q"

    def __init__(self, data: dict):
        self._origin_data = data
        self._constant_data = struct.unpack(self.CONSTANT_STRUCT, data.get(Constant.CONSTANT_BYTES))
        self._ts = None
        self._name = None

    @property
    def pid(self) -> int:
        return int(self._constant_data[OpMarkEnum.PROCESS_ID.value])

    @property
    def tid(self) -> int:
        return int(self._constant_data[OpMarkEnum.THREAD_ID.value])

    @property
    def start_time_us(self) -> float:
        opmark_ns = ProfilerConfig().get_timestamp_from_syscnt(self._constant_data[OpMarkEnum.START_TIME_NS.value])
        time_us = int(opmark_ns) / Constant.NS_TO_US
        return ProfilerConfig().get_local_time(time_us)

    @property
    def end_time_us(self) -> float:
        opmark_ns = ProfilerConfig().get_timestamp_from_syscnt(self._constant_data[OpMarkEnum.END_TIME_NS.value])
        time_us = int(opmark_ns) / Constant.NS_TO_US
        return ProfilerConfig().get_local_time(time_us)

    @property
    def dur(self) -> float:
        return self.end_time_us - self.start_time_us

    @property
    def corr_id(self) -> int:
        return int(self._constant_data[OpMarkEnum.CORRELATION_ID.value])

    @property
    def name(self) -> str:
        return self._name if self._name else self._origin_data.get(self.TLV_TYPE_DICT.get(Constant.NAME), "")

    @property
    def args(self) -> dict:
        return {"correlation_id": self.corr_id}

    @property
    def ts(self) -> float:
        return self._ts

    @ts.setter
    def ts(self, ts: float):
        self._ts = ts

    @name.setter
    def name(self, name: str):
        self._name = name