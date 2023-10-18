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

from ..prof_common_func.constant import Constant
from ..prof_common_func.file_manager import FileManager
from ..prof_common_func.prof_process import ViewProcess
from ..prof_common_func.tree_builder import TreeBuilder
from ..prof_parse.cann_file_parser import CANNFileParser
from ..prof_parse.fwk_cann_relation_parser import FwkCANNRelationParser
from ..prof_parse.fwk_file_parser import FwkFileParser


class OperatorViewParser(ViewProcess):
    OPERATOR_HEADERS = ["Name", "Input Shapes", "Call Stack", "Host Self Duration(us)", "Host Total Duration(us)",
                        "Device Self Duration(us)", "Device Total Duration(us)", "Device Self Duration With AICore(us)",
                        "Device Total Duration With AICore(us)"]
    OPERATOR_VIEW = "operator_details.csv"

    def __init__(self, profiler_path: str, output_path: str, **kwargs):
        super().__init__(profiler_path)
        self._output_path = output_path
        self._torch_op_node = kwargs.get(Constant.TREE_NODE, [])
        self._root_node = None
        if self._torch_op_node == Constant.NULL_VALUE:
            self._torch_op_node = FwkFileParser(self._profiler_path).get_torch_op_tree_node()
        if self._torch_op_node:
            self._root_node = self._torch_op_node[0]
            self._torch_op_node = self._torch_op_node[1:]

    def generate_view(self) -> None:
        if not self._torch_op_node:
            return
        operator_list = [None] * len(self._torch_op_node)
        kernel_dict = self._get_kernel_dict()
        index = 0
        for torch_op_node in self._torch_op_node:
            if torch_op_node.is_profiler_step():
                continue
            kernel_self, kernel_total = [], []
            for corr_id in torch_op_node.corr_id_self:
                kernel_self.extend(kernel_dict.get(corr_id, []))
            for corr_id in torch_op_node.corr_id_total:
                kernel_total.extend(kernel_dict.get(corr_id, []))

            device_self_dur = sum([kernel.dur for kernel in kernel_self])
            device_total_dur = sum([kernel.dur for kernel in kernel_total])
            device_self_dur_with_ai_core = sum([kernel.dur if kernel.is_ai_core else 0 for kernel in kernel_self])
            device_total_dur_with_ai_core = sum([kernel.dur if kernel.is_ai_core else 0 for kernel in kernel_total])
            operator_list[index] = [torch_op_node.event.name, torch_op_node.input_shape, torch_op_node.call_stack,
                                    torch_op_node.host_self_dur, torch_op_node.host_total_dur, device_self_dur,
                                    device_total_dur, device_self_dur_with_ai_core, device_total_dur_with_ai_core]
            index += 1
        del operator_list[index:]
        FileManager.create_csv_file(self._output_path, operator_list, self.OPERATOR_VIEW, self.OPERATOR_HEADERS)

    def _get_kernel_dict(self):
        if not FwkFileParser(self._profiler_path).has_task_queue_data():
            acl_to_npu_dict = CANNFileParser(self._profiler_path).get_acl_to_npu_data()
            for acl_ts in acl_to_npu_dict.keys():
                TreeBuilder.update_tree_node_info(acl_ts, self._root_node)
            return acl_to_npu_dict
        return FwkCANNRelationParser(self._profiler_path).get_kernel_dict()
