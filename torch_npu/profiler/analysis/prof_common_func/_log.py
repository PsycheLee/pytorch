# Copyright (c) 2024, Huawei Technologies.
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
import logging
import socket
import multiprocessing

from ._path_manager import PathManager


def init_logger(output_dir: str, log_level: int = logging.WARNING):
    output_path = os.path.join(output_dir, "logs")
    PathManager.make_dir_safety(output_path)
    log_name = f"{socket.gethostname()}_{multiprocessing.current_process().pid}.log"
    log_file = os.path.join(output_path, log_name)

    root_logger = logging.getLogger()
    for log in root_logger.handlers:
        root_logger.removeHandler(log)

    logging.basicConfig(
        filename=log_file,
        filemode="a",
        format="%(asctime)s [%(levelname)s] [%(process)d] %(filename)s: %(message)s",
        level=log_level,
    )