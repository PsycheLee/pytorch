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

import json
import os
import subprocess
from json import JSONDecodeError

from ..prof_common_func.constant import Constant
from ..prof_common_func.file_manager import FileManager
from ..prof_common_func.path_manager import PathManager
from ..prof_common_func.file_tag import FileTag
from ..prof_bean.step_trace_bean import StepTraceBean


class CANNFileParser:
    COMMAND_SUCCESS = 0
    SUMMARY_DATA_TYPE_DICT = {
        FileTag.MEMORY: None
    }

    def __init__(self, profiler_path: str):
        self._cann_path = PathManager.get_cann_path(profiler_path)
        self._device_path = PathManager.get_device_path(self._cann_path)

    @classmethod
    def _json_load(cls, data: str) -> list:
        if not data:
            return []
        try:
            data = json.loads(data)
        except JSONDecodeError:
            raise RuntimeError("Invalid CANN trace data.")
        if not isinstance(data, list):
            return []
        if data and not isinstance(data[0], dict):
            return []
        if data and "ph" not in data[0].keys():
            return []
        return data

    def export_cann_profiling(self):
        if not os.path.isdir(self._cann_path):
            return
        completed_process = subprocess.run(["msprof", "--export=on", f"--output={self._cann_path}"],
                                           capture_output=True, timeout=2400)
        if completed_process.returncode != self.COMMAND_SUCCESS:
            raise RuntimeError("Export CANN Profiling data failed, please verify that the "
                               "ascend-toolkit is installed and set-env.sh is sourced.")
        summary_files = PathManager.get_device_all_file_list_by_type(self._cann_path, "summary")
        step_trace_data = []
        for file_path in summary_files:
            if os.path.basename(file_path).find("step_trace") != -1:
                step_trace_data = FileManager.read_csv_file(file_path, StepTraceBean)
        if not step_trace_data:
            return
        parsed_step = os.path.basename(file_path).split(".")[0].split("_")[-1]
        for data in step_trace_data:
            step_id = data.step_id
            if step_id != Constant.INVALID_VALUE and step_id != parsed_step:
                completed_process = subprocess.run(
                    ["msprof", "--export=on", f"--output={self._cann_path}", f"--iteration-id={step_id}"],
                    capture_output=True, timeout=2400)
                if completed_process.returncode != self.COMMAND_SUCCESS:
                    raise RuntimeError("Export CANN Profiling data failed, please verify that the "
                                       "ascend-toolkit is installed and set-env.sh is sourced.")

    def get_timeline_all_data(self):
        timeline_data = []
        msprof_file_list = self._get_msprof_file_list()
        for msprof_file in msprof_file_list:
            data = self._json_load(FileManager.file_read_all(msprof_file, "rt"))
            timeline_data.extend(data)
        return timeline_data

    def get_summary_data(self, summary_data_type: int):
        cann_summary_data = self.SUMMARY_DATA_TYPE_DICT.get(summary_data_type)
        return [], cann_summary_data

    def get_acl_and_npu_data(self) -> dict:
        acl_and_npu_data = {}
        msprof_file_list = self._get_msprof_file_list()
        for msprof_file in msprof_file_list:
            all_data = self._json_load(FileManager.file_read_all(msprof_file, "rt"))
            for data in all_data:
                if data.get("name", "") in Constant.ACL_OP_EXE_NAME:
                    acl_and_npu_data.setdefault(data.get("ts"), [])
                elif data.get("name") == "acl_to_npu" and data.get("ph") == "s":
                    acl_and_npu_data.setdefault(data.get("ts"), []).append(data.get("id"))
        return acl_and_npu_data

    def _get_msprof_file_list(self) -> set:
        sub_files = PathManager.get_device_all_file_list_by_type(self._cann_path, "timeline")
        msprof_file_list = set()
        for sub_file in sub_files:
            if not os.path.isfile(sub_file):
                continue
            if os.path.basename(sub_file).find("msprof") != -1:
                msprof_file_list.add(sub_file)
        return msprof_file_list
