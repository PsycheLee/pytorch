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

from ...prof_common_func._constant import Constant
from ...prof_common_func._file_manager import FileManager
from ...prof_common_func._file_tag import FileTag
from ...prof_common_func._log import ProfilerLogger
from ...prof_parse._fwk_file_parser import FwkFileParser
from ...prof_parse._python_trace_parser import PythonTraceParser
from ...prof_view._base_parser import BaseParser

__all__ = []


class TracePreParser(BaseParser):

    def __init__(self, name: str, param_dict: dict):
        super().__init__(name, param_dict)

    def run(self, deps_data: dict):
        ProfilerLogger.init(self._profiler_path, "TracePreParser")
        self.logger = ProfilerLogger.get_instance()
        self.logger.info("TracePreParser start.")
        try:
            torch_op_data = deps_data.get(Constant.TORCH_OP_PARSER, [])
            task_queue_data = deps_data.get(Constant.TASK_QUEUE_PARSER, {})
            enqueue_data = task_queue_data.get("enqueue_data", [])
            dequeue_data = task_queue_data.get("dequeue_data", [])
            _, python_trace_data = PythonTracePreParser(Constant.PYTHON_TRACE_PRE_PARSER, self._param_dict).run(deps_data)
            fwk_trace_data = FwkFileParser(self._profiler_path).get_fwk_trace_data(
                torch_op_data, enqueue_data, dequeue_data, python_trace_data)
            trace_file_path = os.path.join(self._output_path, Constant.TRACE_VIEW_TEMP) if os.path.isdir(
                self._output_path) else self._output_path
            FileManager.create_prepare_trace_json_by_path(trace_file_path, fwk_trace_data)
        except Exception as e:
            self.logger.error("Failed to create prepare trace json, error: %s", str(e), exc_info=True)
            return Constant.FAIL, None
        self.logger.info("TracePreParser finish.")
        return Constant.SUCCESS, None


class TreeBuildParser(BaseParser):

    def __init__(self, name: str, param_dict: dict):
        super().__init__(name, param_dict)

    def run(self, deps_data: dict):
        ProfilerLogger.init(self._profiler_path, "TreeBuildParser")
        self.logger = ProfilerLogger.get_instance()
        self.logger.info("TreeBuildParser start.")
        enqueue_data = deps_data.get(Constant.TASK_QUEUE_PARSER, {}).get("enqueue_data", [])
        torch_op_data = deps_data.get(Constant.TORCH_OP_PARSER, [])
        try:
            torch_op_node = FwkFileParser(self._profiler_path).get_torch_op_tree_node(torch_op_data, enqueue_data)
        except Exception as e:
            self.logger.error("Failed to build torch op tree, error: %s", str(e), exc_info=True)
            return Constant.FAIL, []
        self.logger.info("TreeBuildParser finish.")
        return Constant.SUCCESS, torch_op_node


class TaskQueueParser(BaseParser):

    def __init__(self, name: str, param_dict: dict):
        super().__init__(name, param_dict)

    def run(self, deps_data: dict):
        ProfilerLogger.init(self._profiler_path, "TaskQueueParser")
        self.logger = ProfilerLogger.get_instance()
        self.logger.info("TaskQueueParser start.")
        try:
            enqueue_data, dequeue_data = FwkFileParser(self._profiler_path).get_task_queue_data()
        except Exception as e:
            self.logger.error("Failed to get task queue data, error: %s", str(e), exc_info=True)
            return Constant.FAIL, {}
        self.logger.info("TaskQueueParser finish.")
        return Constant.SUCCESS, {"enqueue_data": enqueue_data, "dequeue_data": dequeue_data}


class TorchOpParser(BaseParser):

    def __init__(self, name: str, param_dict: dict):
        super().__init__(name, param_dict)

    def run(self, deps_data: dict):
        ProfilerLogger.init(self._profiler_path, "TorchOpParser")
        self.logger = ProfilerLogger.get_instance()
        self.logger.info("TorchOpParser start.")
        try:
            torch_op_data = FwkFileParser(self._profiler_path).get_file_data_by_tag(FileTag.TORCH_OP)
        except Exception as e:
            self.logger.error("Failed to get torch op tree, error: %s", str(e), exc_info=True)
            return Constant.FAIL, []
        self.logger.info("TorchOpParser finish.")
        return Constant.SUCCESS, torch_op_data


class PythonTracePreParser(BaseParser):

    def __init__(self, name: str, param_dict: dict):
        super().__init__(name, param_dict)

    def run(self, deps_data: dict):
        ProfilerLogger.init(self._profiler_path, "PythonTracePreParser")
        self.logger = ProfilerLogger.get_instance()
        self.logger.info("PythonTracePreParser start.")
        try:
            fwk_file_parser = FwkFileParser(self._profiler_path)
            trace_hash_data = fwk_file_parser.get_file_data_by_tag(FileTag.PYTHON_TRACER_HASH)
            func_call_data = fwk_file_parser.get_file_data_by_tag(FileTag.PYTHON_TRACER_FUNC)
            if not (trace_hash_data and func_call_data):
                return Constant.SUCCESS, []
            torch_op_data = deps_data.get(Constant.TORCH_OP_PARSER, [])
            task_queue_data = deps_data.get(Constant.TASK_QUEUE_PARSER, {})
            enqueue_data = task_queue_data.get("enqueue_data", [])
            dequeue_data = task_queue_data.get("dequeue_data", [])
            torch_op_tids = fwk_file_parser.get_torch_op_tids(torch_op_data)
            task_queue_tids = fwk_file_parser.get_task_queue_tids(enqueue_data, dequeue_data)
            python_trace_parser = PythonTraceParser(torch_op_tids | task_queue_tids, trace_hash_data, func_call_data)
            python_tracer_data = python_trace_parser.gen_python_trace_event_data()
        except Exception as e:
            self.logger.error("Failed to get python tracer data, error: %s", str(e), exc_info=True)
            return Constant.FAIL, []
        self.logger.info("PythonTracePreParser finish.")
        return Constant.SUCCESS, python_tracer_data
