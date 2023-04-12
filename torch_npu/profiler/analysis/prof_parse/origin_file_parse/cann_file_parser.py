import json
import os
import subprocess
from json import JSONDecodeError

from prof_common_func.constant import print_error
from prof_common_func.file_manager import FileManager
from prof_common_func.path_manager import PathManager
from prof_config.view_parser_config import ViewParserConfig
from prof_common_func.file_tag import FileTag


class CANNFileParser:
    COMMAND_SUCCESS = 0
    SUMMARY_DATA_TYPE_DICT = {
        FileTag.MEMORY: None
    }
    def __init__(self, profiler_path: str):
        self._cann_path = PathManager.get_cann_path(profiler_path)
        self._device_path = PathManager.get_device_path(self._cann_path)

    def export_cann_profiling(self):
        if not os.path.isdir(self._cann_path):
            return
        completed_process = subprocess.run(f"msprof --export=on --output={self._cann_path}", shell=True,
                                           capture_output=True, timeout=2400)
        if completed_process.returncode != self.COMMAND_SUCCESS:
            print_error(os.path.basename(__file__), "Export CANN Profiling data failed, please verify that the "
                                                    "ascend-toolkit is installed and set-env.sh is sourced.")

    def get_timeline_data(self):
        timeline_data = []
        timeline_path = os.path.join(self._device_path, "timeline")
        if not os.path.isdir(timeline_path):
            return timeline_data
        sub_files = os.listdir(os.path.realpath(timeline_path))
        msprof_file_list = set()
        for sub_file in sub_files:
            if sub_file.find("msprof") != -1:
                msprof_file = os.path.join(timeline_path, sub_file)
                if os.path.isfile(msprof_file):
                    msprof_file_list.add(msprof_file)
        for msprof_file in msprof_file_list:
            data = FileManager.file_read_all(msprof_file, "rt")
            try:
                data = json.loads(data)
            except JSONDecodeError:
                print_error(os.path.basename(__file__), "Invalid CANN trace data.")
                continue
            if not isinstance(data, list):
                continue
            if data and not isinstance(data[0], dict):
                continue
            if "ph" not in data[0].keys():
                continue
            timeline_data.extend(data)
        return timeline_data

    def get_summary_data(self, summary_data_type: int):
        cann_summary_data = self.SUMMARY_DATA_TYPE_DICT.get(summary_data_type)
        return [], cann_summary_data
