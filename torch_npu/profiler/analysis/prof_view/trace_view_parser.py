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

import os

from ..prof_common_func.constant import Constant
from ..prof_common_func.file_manager import FileManager
from ..prof_common_func.prof_process import ViewProcess
from ..prof_common_func.trace_event_manager import TraceEventManager
from ..prof_common_func.tree_builder import TreeBuilder
from ..prof_parse.fwk_cann_relation_parser import FwkCANNRelationParser
from ..profiler_config import ProfilerConfig
from ..prof_parse.cann_file_parser import CANNFileParser
from ..prof_parse.fwk_file_parser import FwkFileParser


class TraceViewParser(ViewProcess):
    TRACE_VIEW = "trace_view.json"

    def __init__(self, profiler_path: str, output_path: str, **kwargs):
        super().__init__(profiler_path)
        self._output_path = output_path
        self._trace_file_path = os.path.join(self._output_path, self.TRACE_VIEW) if os.path.isdir(
            self._output_path) else self._output_path
        self._torch_op_node = kwargs.get(Constant.TREE_NODE, [])
        self._root_node = None
        if self._torch_op_node:
            self._root_node = self._torch_op_node[0]
            self._torch_op_node = self._torch_op_node[1:]

    @staticmethod
    def _prune_trace_by_level(json_data: list) -> list:
        prune_config = ProfilerConfig().get_prune_config()
        prune_process = ProfilerConfig().get_prune_process()
        if not prune_config or not json_data:
            return json_data
        result = []
        prune_pid = []
        for data in json_data:
            if data.get("name", "") == "process_name" and data.get("args", {}).get("name", "") in prune_process:
                prune_pid.append(data.get("pid", ""))
        for data in json_data:
            prune_flag = False
            if data.get("pid") in prune_pid:
                continue
            for prune_key in prune_config:
                if data.get("name", "").startswith(prune_key) or data.get("args", {}).get("name", "") == prune_key:
                    prune_flag = True
                    break
            if not prune_flag:
                result.append(data)
        return result

    def generate_view(self) -> None:
        if self._torch_op_node == Constant.NULL_VALUE:
            fwk_trace_data = FwkFileParser(self._profiler_path).get_fwk_trace_data()
            FileManager.create_json_file_by_path(self._trace_file_path, fwk_trace_data)
            return
        trace_data = self._prune_trace_by_level(CANNFileParser(self._profiler_path).get_timeline_all_data())
        if self._torch_op_node:
            trace_data.extend(self._get_flow_event())
        FileManager.append_trace_view_json(self._trace_file_path, trace_data)

    def _get_flow_event(self) -> list:
        flow_event_list = []
        if not FwkFileParser(self._profiler_path).has_task_queue_data():
            acl_to_npu_dict = CANNFileParser(self._profiler_path).get_acl_to_npu_data()
            for acl_ts in acl_to_npu_dict.keys():
                matched_torch_op = TreeBuilder.match_self_torch_op(acl_ts, self._root_node)
                if not matched_torch_op:
                    continue
                kernel_list = acl_to_npu_dict.get(acl_ts, [])
                for kernel in kernel_list:
                    flow_event_list.extend(
                        TraceEventManager.create_torch_to_npu_flow(matched_torch_op.event, kernel))
            return flow_event_list
        kernel_dict = FwkCANNRelationParser(self._profiler_path).get_kernel_dict()
        for torch_op_node in self._torch_op_node:
            for corr_id in torch_op_node.corr_id_self:
                kernel_list = kernel_dict.get(corr_id, [])
                for kernel in kernel_list:
                    flow_event_list.extend(TraceEventManager.create_torch_to_npu_flow(torch_op_node.event, kernel))
        return flow_event_list
