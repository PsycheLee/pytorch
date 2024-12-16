import os
import socket
import logging
from logging.handlers import RotatingFileHandler
import torch

from ...utils._path_manager import PathManager
from ..analysis.prof_common_func._constant import print_info_msg
from ..analysis.prof_common_func._constant import print_warn_msg
from ..analysis.prof_common_func._constant import print_error_msg

logger = logging.getLogger("DynamicProfiler")
logger_monitor = logging.getLogger("DynamicProfilerMonitor")


def init_logger(logger_: logging.Logger, path: str, is_monitor_process: bool = False):
    path = os.path.join(path, 'log')
    if not os.path.exists(path):
        PathManager.make_dir_safety(path)
    worker_name = "{}".format(socket.gethostname())
    log_name = "dp_{}_{}_rank_{}.log".format(worker_name, os.getpid(), _get_rank_id())
    if is_monitor_process:
        log_name = "monitor_" + log_name
    log_file = os.path.join(path, log_name)
    if not os.path.exists(log_file):
        PathManager.create_file_safety(log_file)
    handler = RotatingFileHandler(filename=log_file, maxBytes=1024 * 200, backupCount=1)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] [%(process)d] %(filename)s: %(message)s")
    handler.setFormatter(formatter)
    logger_.setLevel(logging.DEBUG)
    logger_.addHandler(handler)


class LoggerEnum:
    INFO = "INFO"
    WARNING = "WARNING"
    ERROR = "ERROR"


def print_log(message: str, model: str = LoggerEnum.INFO, print_logger: logging.Logger = None):
    if print_logger is not None:
        if model == LoggerEnum.WARNING:
            print_logger.warning(message)
        elif model == LoggerEnum.ERROR:
            print_logger.error(message)
        print_logger.info(message)
        return
    if model == LoggerEnum.WARNING:
        print_warn_msg(message)
    elif model == LoggerEnum.ERROR:
        print_error_msg(message)
    else:
        print_info_msg(message)


def _get_rank_id() -> int:
    try:
        rank_id = os.environ.get('RANK')
        if rank_id is None and torch.distributed.is_available() and torch.distributed.is_initialized():
            rank_id = torch.distributed.get_rank()
        if not isinstance(rank_id, int):
            rank_id = int(rank_id)
    except Exception as ex:
        print_warn_msg(f"Get rank id  {str(ex)}, rank_id will be set to -1 !")
        rank_id = -1

    return rank_id


def _get_device_id() -> int:
    try:
        device_id = os.environ.get('LOCAL_RANK')
        if not isinstance(device_id, int):
            device_id = int(device_id)
    except Exception as ex:
        print_warn_msg(f"Get device id  {str(ex)}, device_id will be set to -1 !")
        device_id = -1

    return device_id


def _dyno_str_to_json(res: str):
    res_dict = {}
    pairs = str(res).split("\n")
    char_equal = '='
    for pair in pairs:
        str_split = pair.split(char_equal)
        if len(str_split) == 2:
            res_dict[str_split[0]] = str_split[1]

    return res_dict
