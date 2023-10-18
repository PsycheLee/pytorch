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
from datetime import datetime
from multiprocessing import Process
from multiprocessing import Pool

from .prof_common_func.constant import Constant
from .prof_common_func.file_manager import FileManager
from .prof_common_func.trace_event_manager import TraceEventManager
from .prof_parse.cann_file_parser import CANNFileParser
from .prof_parse.fwk_file_parser import FwkFileParser
from .prof_view.trace_view_parser import TraceViewParser
from .prof_view.view_parser_factory import ViewParserFactory
from .prof_common_func.path_manager import ProfilerPathManager
from ...utils.path_manager import PathManager
from .profiler_config import ProfilerConfig


class NpuProfiler:

    @classmethod
    def analyse(cls, input_path: str, analysis_type: str = Constant.TENSORBOARD_TRACE_HANDLER, output_path: str = None,
                **kwargs):
        input_path = ProfilerPathManager.get_realpath(input_path)
        cls._check_input_path(input_path)
        profiler_path_list = ProfilerPathManager.get_profiler_path_list(input_path)
        if not profiler_path_list:
            return
        if len(profiler_path_list) == 1:
            profiling_parser = ProfilingParser(profiler_path_list[0], analysis_type, output_path, kwargs)
            profiling_parser.analyse_profiling_data()
            return
        # 进程池管理多profiling数据的解析
        pool = Pool()
        for profiler_path in profiler_path_list:
            PathManager.check_directory_path_writeable(profiler_path)
            profiling_parser = ProfilingParser(profiler_path, analysis_type, output_path, kwargs)
            pool.apply_async(profiling_parser.analyse_profiling_data)
        pool.close()
        pool.join()

    @classmethod
    def _check_input_path(cls, path: str):
        PathManager.check_input_directory_path(path)
        PathManager.check_path_owner_consistent(path)


class ProfilingParser:
    def __init__(self, profiler_path: str, analysis_type: str, output_path: str, kwargs: dict):
        self._profiler_path = profiler_path
        self._analysis_type = analysis_type
        self._output_path = output_path
        self._kwargs = kwargs
        self._torch_op_node = Constant.NULL_VALUE
        self._start_time = datetime.utcnow()
        if analysis_type == Constant.TENSORBOARD_TRACE_HANDLER:
            self._output_path = os.path.join(profiler_path, Constant.OUTPUT_DIR)
            PathManager.remove_path_safety(self._output_path)
            PathManager.make_dir_safety(self._output_path)

    def analyse_profiling_data(self):
        print(f"[INFO] [{os.getpid()}] profiler.py: Start parsing profiling data: {self._profiler_path}")
        ProfilerConfig().load_info(self._profiler_path)
        if ProfilerPathManager.get_cann_path(self._profiler_path):
            self.pre_parse()
        view_parser_list = ViewParserFactory(self._profiler_path, self._analysis_type).create_view_parser(
            self._output_path, self._kwargs, self._torch_op_node)
        for view_parser in view_parser_list:
            view_parser.start()
        for view_parser in view_parser_list:
            view_parser.join()
        if self._analysis_type == Constant.TENSORBOARD_TRACE_HANDLER:
            self._simplify_data()
        end_time = datetime.utcnow()
        print(f"[INFO] [{os.getpid()}] profiler.py: All profiling data parsed in a total time of "
              f"{end_time - self._start_time}")

    def pre_parse(self) -> list:
        cann_file_parser = CANNFileParser(self._profiler_path)
        cann_file_parser.check_prof_data_size()
        p1 = Process(target=cann_file_parser.export_cann_profiling, args=(ProfilerConfig().data_simplification,))
        p1.start()
        p2 = Process(target=self.generate_fwk_trace)
        p2.start()
        self._torch_op_node = FwkFileParser(self._profiler_path).get_torch_op_tree_node()
        p1.join()
        p2.join()
        end_time = datetime.utcnow()
        print(f"[INFO] [{os.getpid()}] profiler.py: CANN profiling data parsed "
              f"in a total time of {end_time - self._start_time}")

    def generate_fwk_trace(self):
        fwk_trace_data = FwkFileParser(self._profiler_path).get_fwk_trace_data()
        file_path = os.path.join(self._output_path, TraceViewParser.TRACE_VIEW) if os.path.isdir(
            self._output_path) else self._output_path
        FileManager.create_json_file_by_path(file_path, fwk_trace_data)

    def _simplify_data(self):
        if not ProfilerConfig().data_simplification:
            return
        target_path = os.path.join(self._profiler_path, Constant.FRAMEWORK_DIR)
        PathManager.remove_path_safety(target_path)
