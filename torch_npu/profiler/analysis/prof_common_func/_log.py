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
import socket
import multiprocessing
import logging
from logging.handlers import RotatingFileHandler

from ._path_manager import PathManager


def init_logger(output_dir: str, log_level: int = logging.INFO, max_bytes: int = 100 * 1024 * 1024, backup_count: int = 5):
    """
    Initialize the logger for profiler analysis.
    Args:
        output_dir (str): The output directory of profiler, eg: path_to/xxx_ascend_pt.
        log_level (int): The log level, default is logging.INFO.
        max_bytes (int): The maximum number of bytes for each log file, default is 100 * 1024 * 1024.
        backup_count (int): The number of backup log files, default is 5.
    """
    output_path = os.path.join(output_dir, "logs")
    PathManager.make_dir_safety(output_path)
    log_name = f"analysis_{socket.gethostname()}_{multiprocessing.current_process().pid}.log"
    log_file = os.path.join(output_path, log_name)
    
    root_logger = logging.getLogger()
    for handler in root_logger.handlers:
        root_logger.removeHandler(handler)

    rotating_handler = RotatingFileHandler(
        filename=log_file,
        mode="a",
        maxBytes=max_bytes,
        backupCount=backup_count,
        encoding="utf-8"
    )
    
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] [%(process)d] %(filename)s:%(lineno)d: %(message)s")
    rotating_handler.setFormatter(formatter)
    
    root_logger.setLevel(log_level)
    root_logger.addHandler(rotating_handler)