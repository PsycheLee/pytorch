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
from ...prof_common_func._constant import Constant
from ...prof_common_func._log import ProfilerLogger
from ...prof_parse._cann_file_parser import CANNFileParser
from .._base_parser import BaseParser

__all__ = []


class CannTimelinePreParser(BaseParser):
    def __init__(self, name: str, param_dict: dict):
        super().__init__(name, param_dict)
        self._dequeue_data = []

    def run(self, deps_data: dict):
        ProfilerLogger.init(self._profiler_path, "CannTimelinePreParser")
        self.logger = ProfilerLogger.get_instance()
        self.logger.info("CannTimelinePreParser start.")
        try:
            msprof_timeline_data = CANNFileParser(self._profiler_path).get_timeline_all_data()
        except Exception as e:
            self.logger.error("Failed to get msprof timeline data, error: %s", str(e), exc_info=True)
            return Constant.FAIL, []
        self.logger.info("CannTimelinePreParser finish.")
        return Constant.SUCCESS, msprof_timeline_data