import os
import socket
from datetime import datetime

from ..utils.path_manager import PathManager
from .analysis.prof_common_func.constant import Constant
from .analysis.prof_common_func.singleton import Singleton
from .analysis.prof_common_func.constant import print_warn_msg


@Singleton
class ProfManager:
    DEFAULT_PROF_SUFFIX = "{}_{}".format(socket.gethostname(), str(os.getpid()))

    def __init__(self):
        self._prof_path = None
        self._is_initialized = False

    def init(self, worker_name: str = None, dir_path: str = None) -> None:
        if worker_name and not isinstance(worker_name, str):
            print_warn_msg("Input work_name must be str, use default value instead.")
            worker_name = None
        if dir_path and not isinstance(dir_path, str):
            print_warn_msg("Input dir_path must be str, use default value instead.")
            dir_path = None

        if dir_path is None:
            dir_path = os.getenv(Constant.ASCEND_WORK_PATH, default=None)
            dir_path = os.path.join(os.path.abspath(dir_path), Constant.PROFILING_WORK_PATH) if dir_path else os.getcwd()

        if not worker_name:
            worker_name = "{}_{}".format(socket.gethostname(), str(os.getpid()))
        span_name = "{}_{}_ascend_pt".format(worker_name, datetime.utcnow().strftime("%Y%m%d%H%M%S.%f")[:-3])
        self._prof_path = os.path.join(dir_path, span_name)
        PathManager.check_input_directory_path(self._prof_path)
        PathManager.make_dir_safety(self._prof_path)
        PathManager.check_directory_path_writeable(self._prof_path)
        self._is_initialized = True

    def get_prof_dir(self) -> str:
        return self._prof_path

    def is_initialized(self) -> bool:
        return self._is_initialized
