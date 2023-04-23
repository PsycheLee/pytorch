import os
import re

from prof_common_func.file_manager import FileManager
from prof_common_func.path_manager import PathManager
from prof_parse.bean.op_summary_bean import OpSummaryBean
from prof_parse.tb_view.base_view_parser import BaseViewParser


class KernelViewParser(BaseViewParser):
    def __init__(self, profiler_path: str, output_path: str):
        super().__init__(profiler_path, output_path)

    def generate_view(self: any) -> None:
        if self._output_path:
            return
        sub_files = PathManager.get_device_all_file_list_by_type(PathManager.get_cann_path(self._profiler_path),
                                                                 "summary")
        summary_data = []
        has_headers = False
        step_id = []
        for sub_file in sub_files:
            if not re.match(r"^op_summary_\d_\d+\.csv", os.path.basename(sub_file)) and not re.match(
                    r"^op_summary_\d_\d+_\d+\.csv", os.path.basename(sub_file)):
                continue
            if re.match(r"^op_summary_\d_\d+_\d+\.csv", os.path.basename(sub_file)):
                step_id = [os.path.basename(sub_file).split(".")[0].split("_")[-1]]
            all_data = FileManager.read_csv_file(sub_file, OpSummaryBean)
            for data in all_data:
                if not has_headers:
                    summary_data.append(data.headers(step_id))
                    has_headers = True
                summary_data.append(step_id + data.row)
        FileManager.create_csv_file(self._profiler_path, summary_data, "kernel_details.csv")
