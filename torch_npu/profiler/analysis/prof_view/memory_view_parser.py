# Copyright (c) 2020, Huawei Technologies.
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

from ..prof_view.base_view_parser import BaseViewParser
from ..prof_parse.cann_file_parser import CANNFileParser
from ..prof_common_func.file_tag import FileTag
from ..prof_parse.fwk_file_parser import FwkFileParser
from ..prof_common_func.file_manager import FileManager
from ..prof_bean.memory_use_bean import MemoryUseBean
from ..prof_common_func.constant import Constant
from ..prof_common_func.constant import print_warn


class MemoryViewParser(BaseViewParser):
    HEADERS = ["Tag", "Operator", "Size(KB)", "Allocation Time(ms)", "Release Time(ms)", "Duration(ms)",
               "Allocation Total Allocated(MB)", "Allocation Total Reserved(MB)", "Release Total Allocated(MB)",
               "Release Total Reserved(MB)", "Device Type"]
    NPU_ID = 9
    CPU_ID = 0

    def __init__(self, profiler_path: str):
        super().__init__(profiler_path)

    def generate_view(self: any, output_path: str = None) -> None:
        memory_data, _ = CANNFileParser(self._profiler_path).get_summary_data(FileTag.MEMORY)
        self._add_pta_memory_data(memory_data)
        FileManager.create_csv_file(self._profiler_path, memory_data, "memory_view.csv", self.HEADERS)

    def _check_whether_invalid_match(self: any, record1: MemoryUseBean, record2: MemoryUseBean):
        if record1.alloc_size * record2.alloc_size >= 0 or abs(record1.alloc_size) != abs(record2.alloc_size):
            print_warn(f"Memory records matching fails, alloc_sizes are {record1.alloc_size} and {record2.alloc_size}")
            return True
        return False

    def _find_torch_ops_by_binary_search(self: any, ts: float, torch_ops: list):
        right = len(torch_ops) - 1
        left = 0
        while right > left + 1:
            mid = left + (right - left) // 2
            if ts >= torch_ops[mid].ts:
                left = mid
            else:
                right = mid - 1
        return left

    def _combine_memory_record(self: any, record1: MemoryUseBean, record2: MemoryUseBean, torch_ops: list) -> list:
        if record1.alloc_size < 0:
            release_record, allocate_record = record1, record2
        else:
            release_record, allocate_record = record2, record1
        start_allocate_ts = allocate_record.time_us
        if not len(torch_ops):
            print_warn(f"lack of torch ops to connect memory record, "
                       f"whose process id is {record1.pid} and thread id is {record1.tid}.")
            return []
        matched_torch_op_idx = self._find_torch_ops_by_binary_search(start_allocate_ts, torch_ops)
        matched_torch_op = torch_ops[matched_torch_op_idx]
        device_tag = 'None'
        if allocate_record.device_type == self.NPU_ID:
            device_tag = "NPU"
        return [Constant.PTA, matched_torch_op.name, allocate_record.alloc_size / 1024.0,
                allocate_record.time_us / 1000.0, release_record.time_us / 1000.0,
                (release_record.time_us - allocate_record.time_us) / 1000.0,
                allocate_record.total_allocated / 1024.0 ** 2, allocate_record.total_reserved / 1024.0 ** 2,
                release_record.total_allocated / 1024.0 ** 2, release_record.total_reserved / 1024.0 ** 2, device_tag]

    def _add_pta_memory_data(self, memory_data_list: list):
        memory_data = FwkFileParser(self._profiler_path).get_file_data_by_tag(FileTag.MEMORY)
        torch_op_data = FwkFileParser(self._profiler_path).get_file_data_by_tag(FileTag.TORCH_OP)
        pta_memory_dict = {}
        torch_op_dict = {}
        pta_memory_record = []
        for memory_re in memory_data:
            if memory_re.device_type == self.NPU_ID:
                ptid_key = memory_re.pid
                pta_memory_dict.setdefault(ptid_key, []).append(memory_re)
        for torch_op in torch_op_data:
            ptid_key = torch_op.pid
            torch_op_dict.setdefault(ptid_key, []).append(torch_op)
        for ptid_key in pta_memory_dict:
            memory_records = pta_memory_dict.get(ptid_key, [])
            torch_ops = torch_op_dict.get(ptid_key, [])
            torch_ops = sorted(torch_ops, key=lambda x: x.ts)
            memory_dict = {}
            for memory_record in memory_records:
                if memory_record.ptr not in memory_dict or \
                        self._check_whether_invalid_match(memory_dict.get(memory_record.ptr), memory_record):
                    memory_dict[memory_record.ptr] = memory_record
                else:
                    pta_memory_record.append(
                        self._combine_memory_record(memory_dict.get(memory_record.ptr), memory_record, torch_ops))
                    del memory_dict[memory_record.ptr]
        memory_data_list.extend(pta_memory_record)
        return
