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

from .communication_parser import CommunicationParser
from .kernel_view_parser import KernelViewParser
from .operator_view_parser import OperatorViewParser
from .trace_step_time_parser import TraceStepTimeParser
from .trace_view_parser import TraceViewParser
from ..prof_common_func.constant import Constant
from ..prof_config.view_parser_config import ViewParserConfig


class ViewParserFactory:
    def __init__(self, profiler_path: str, analysis_type: str):
        self._profiler_path = profiler_path
        self._analysis_type = analysis_type

    def create_view_parser(self, output_path: str, kwargs: dict, torch_op_node: list):
        view_parser_list = []
        step_node = []
        if torch_op_node:
            for level1_node in torch_op_node[0].child_node_list:
                if level1_node.is_profiler_step():
                    step_node.append(level1_node)
        for view_parser in ViewParserConfig.CONFIG_DICT.get(self._analysis_type):
            if view_parser in [KernelViewParser, TraceStepTimeParser, CommunicationParser]:
                view_parser_list.append(view_parser(self._profiler_path, output_path, step_node=step_node))
            if view_parser in [OperatorViewParser, TraceViewParser]:
                view_parser_list.append(view_parser(self._profiler_path, output_path, tree_node=torch_op_node))
            else:
                view_parser_list.append(view_parser(self._profiler_path, output_path, **kwargs))
        return view_parser_list
