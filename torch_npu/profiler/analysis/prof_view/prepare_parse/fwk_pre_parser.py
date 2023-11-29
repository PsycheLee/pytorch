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
import datetime
import os

from ...prof_common_func.constant import print_error_msg, Constant
from ...prof_common_func.file_manager import FileManager
from ...prof_parse.fwk_file_parser import FwkFileParser
from ...prof_view.base_parser import BaseParser


class TracePreParser(BaseParser):
    TRACE_VIEW = "trace_view.json"

    def __init__(self, name: str, param_dict: dict):
        super().__init__(name, param_dict)

    def run(self, deps_data: dict):
        print("trace_prepare parser start:", datetime.datetime.utcnow())
        try:
            fwk_trace_data = FwkFileParser(self._profiler_path).get_fwk_trace_data()
            trace_file_path = os.path.join(self._output_path, self.TRACE_VIEW) if os.path.isdir(
                self._output_path) else self._output_path
            FileManager.create_prepare_trace_json_by_path(trace_file_path, fwk_trace_data)
        except Exception:
            print_error_msg("Failed to preprocess framework trace data.")
            return Constant.FAIL, None
        print("trace_prepare parser end:", datetime.datetime.utcnow())
        return Constant.SUCCESS, None


class TreeBuildParser(BaseParser):

    def __init__(self, name: str, param_dict: dict):
        super().__init__(name, param_dict)

    def run(self, deps_data: dict):
        print("tree_build parser start:", datetime.datetime.utcnow())
        try:
            torch_op_node = FwkFileParser(self._profiler_path).get_torch_op_tree_node()
        except Exception:
            print_error_msg("Failed to build torch op tree.")
            return Constant.FAIL, []
        print("tree_build parser end:", datetime.datetime.utcnow())
        return Constant.SUCCESS, torch_op_node
