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

from ..prof_common_func.file_tag import FileTag
from ..prof_common_func.tree_builder import TreeBuilder, TorchOpNode
from ..prof_parse.cann_file_parser import CANNFileParser
from ..prof_parse.fwk_file_parser import FwkFileParser


class FwkCANNRelationParser:
    def __init__(self, profiler_path: str):
        self._profiler_path = profiler_path

    def build_torch_op_tree(self) -> TorchOpNode:
        fwk_parser = FwkFileParser(self._profiler_path)
        torch_op_list = fwk_parser.get_file_data_by_tag(FileTag.TORCH_OP)
        if not torch_op_list:
            return TorchOpNode()
        root_node = TreeBuilder.build_tree(torch_op_list)

        acl_to_npu_dict = CANNFileParser(self._profiler_path).get_acl_to_npu_data()
        enqueue_data_list, dequeue_data_list = fwk_parser.get_task_queue_data()
        if not all([acl_to_npu_dict, enqueue_data_list, dequeue_data_list]):
            return root_node

        acl_start_time_list = sorted(list(acl_to_npu_dict.keys()))
        corr_id_dict = {}
        index = 0
        for acl_start_time in acl_start_time_list:
            while index < len(dequeue_data_list):
                if dequeue_data_list[index].ts > acl_start_time:
                    break
                if acl_start_time > dequeue_data_list[index].ts + dequeue_data_list[index].dur:
                    index += 1
                    continue
                corr_id_dict[dequeue_data_list[index].corr_id] = acl_start_time
                index += 1
                break

        for enqueue_data in enqueue_data_list:
            acl_start_time = corr_id_dict.get(enqueue_data.corr_id)
            kernel_list = acl_to_npu_dict.get(acl_start_time, [])
            if not kernel_list:
                continue
            device_dur = sum([kernel.dur for kernel in kernel_list])
            device_dur_with_ai_core = sum([kernel.dur for kernel in kernel_list if kernel.is_ai_core])
            min_ts = min([kernel.ts for kernel in kernel_list])
            max_ts = max([kernel.ts for kernel in kernel_list])
            TreeBuilder.find_call_node(enqueue_data.ts, acl_start_time,
                                       [device_dur, device_dur_with_ai_core, min_ts, max_ts], root_node)
        return root_node
