import struct
from enum import Enum
from ..profiler_config import ProfilerConfig
from ..prof_common_func.constant import Constant

__all__ = []


class PythonFuncCallEnum(Enum):
    START_NS = 0
    THREAD_ID = 1
    PROCESS_ID = 2
    HASH_KEY = 3
    TRACE_TAG = 4


class PythonFuncCallBean:

    CONSTANT_STRUCT = "<4QB"

    def __init__(self, data):
        self._constant_data = struct.unpack(self.CONSTANT_STRUCT, data.get(Constant.CONSTANT_BYTES))
        self._start_ns = ProfilerConfig().get_local_time(
            ProfilerConfig().get_timestamp_from_syscnt(self._constant_data[PythonFuncCallEnum.START_NS.value]))
        self._tid = int(self._constant_data[PythonFuncCallEnum.THREAD_ID.value])
        self._pid = int(self._constant_data[PythonFuncCallEnum.PROCESS_ID.value])
        self._key = int(self._constant_data[PythonFuncCallEnum.HASH_KEY.value])
        self._trace_tag = int(self._constant_data[PythonFuncCallEnum.TRACE_TAG.value])

    @property
    def start_ns(self) -> int:
        return self._start_ns

    @property
    def tid(self) -> int:
        return self._tid

    @property
    def pid(self) -> int:
        return self._pid

    @property
    def trace_tag(self) -> int:
        return self._trace_tag

    @property
    def key(self) -> int:
        return self._key
