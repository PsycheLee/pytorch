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

from decimal import Decimal

from ..prof_common_func.constant import Constant


class GeOpMemoryBean:
    def __init__(self, data: list):
        self._data = data

    @property
    def row(self) -> list:
        return [self.name, self.size, str(self.allocation_time) + "\t", str(self.release_time) + "\t", float(self.dur),
                self.allocation_total_allocated, self.allocation_total_reserved, self.release_total_allocated,
                self.release_total_reserved, self.device]

    @property
    def name(self):
        return "cann::" + self._data.get("Name")

    @property
    def size(self):
        return self._data.get("Size(KB)")

    @property
    def allocation_time(self) -> Decimal:
        alloc_time = self._data.get("Allocation Time(us)", "0")
        alloc_time_dcm = Decimal(str(alloc_time))
        return alloc_time_dcm

    @property
    def dur(self) -> Decimal:
        dur = self._data.get("Duration(us)", "0")
        dur_dcm = Decimal(str(dur))
        return dur_dcm

    @property
    def release_time(self) -> Decimal:
        if self.allocation_time and self.dur:
            return self.allocation_time + self.dur
        return Decimal("0")

    @property
    def allocation_total_allocated(self):
        size_kb = self._data.get("Allocation Total Allocated(KB)")
        return float(size_kb) / Constant.KB_TO_MB if size_kb else None

    @property
    def allocation_total_reserved(self):
        size_kb = self._data.get("Allocation Total Reserved(KB)")
        return float(size_kb) / Constant.KB_TO_MB if size_kb else None

    @property
    def release_total_allocated(self):
        size_kb = self._data.get("Release Total Allocated(KB)")
        return float(size_kb) / Constant.KB_TO_MB if size_kb else None

    @property
    def release_total_reserved(self):
        size_kb = self._data.get("Release Total Reserved(KB)")
        return float(size_kb) / Constant.KB_TO_MB if size_kb else None

    @property
    def device(self):
        return self._data.get("Device")
