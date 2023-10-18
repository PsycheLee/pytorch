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

from .fwk_file_parser import FwkFileParser
from ..prof_bean.torch_op_node import TorchOpNode
from ..prof_common_func.constant import Constant
from ..prof_common_func.tree_builder import TreeBuilder
from ..prof_parse.cann_file_parser import CANNFileParser


class FwkCANNRelationParser:
    def __init__(self, profiler_path: str):
        self._profiler_path = profiler_path

    @classmethod
    def _update_step_node_info(cls, step_node_list: list, acl_start_time_list: list):
        step_node_list.sort(key=lambda x: x.start_time)
        index = 0
        for acl_start_time in acl_start_time_list:
            while index < len(step_node_list):
                step_node = step_node_list[index]
                if step_node.start_time <= acl_start_time <= step_node.end_time:
                    step_node.update_corr_id_total(acl_start_time)
                    break
                if acl_start_time < step_node.start_time:
                    break
                index += 1

    def get_kernel_dict(self) -> dict:
        acl_to_npu_dict = CANNFileParser(self._profiler_path).get_acl_to_npu_data()
        dequeue_data_list = FwkFileParser(self._profiler_path).get_dequeue_data()
        if not dequeue_data_list:
            return acl_to_npu_dict
        kernel_dict = {}
        index = 0
        acl_start_time_list = sorted(list(acl_to_npu_dict.keys()))
        for acl_start_time in acl_start_time_list:
            while index < len(dequeue_data_list):
                if dequeue_data_list[index].ts > acl_start_time:
                    break
                if acl_start_time <= dequeue_data_list[index].ts + dequeue_data_list[index].dur:
                    kernel_dict.setdefault(dequeue_data_list[index].corr_id, []).extend(
                        acl_to_npu_dict.get(acl_start_time, []))
                    break
                index += 1
        return kernel_dict

    def get_step_range(self, step_node_list: list):
        if not step_node_list:
            return []
        dequeue_data_list = FwkFileParser(self._profiler_path).get_dequeue_data()
        if not dequeue_data_list:
            acl_to_npu_dict = CANNFileParser(self._profiler_path).get_acl_to_npu_data()
            acl_start_time_list = sorted(list(acl_to_npu_dict.keys()))
            self._update_step_node_info(step_node_list, acl_start_time_list)
            kernel_dict = acl_to_npu_dict
        else:
            kernel_dict = self.get_kernel_dict()
        step_range = []
        for step_node in step_node_list:
            kernel_list = []
            for corr_id in step_node.corr_id_total:
                kernel_list.extend(kernel_dict.get(corr_id, []))
            step_id = step_node.event.name.split("#")[-1]
            device_start_ts = min([kernel.ts for kernel in kernel_list])
            device_end_ts = max([kernel.ts + kernel.dur for kernel in kernel_list])
            step_range.append(
                {Constant.STEP_ID: step_id, Constant.START_TS: device_start_ts,
                 Constant.END_TS: max(device_end_ts, step_node.end_time), Constant.COMM_OPS: {}})
        return step_range
