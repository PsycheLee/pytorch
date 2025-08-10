import struct
from enum import Enum
from .._profiler_config import ProfilerConfig
from ..prof_common_func._constant import Constant

__all__ = []


class PythonTracerFuncEnum(Enum):
    START_NS = 0
    THREAD_ID = 1
    PROCESS_ID = 2
    HASH_KEY = 3
    TRACE_TAG = 4


class PythonTracerFuncBean:

    CONSTANT_STRUCT = "<4QB"
    _constant_unpacker = struct.Struct(CONSTANT_STRUCT)

    def __init__(self, data: dict):
        self._origin_data = data
        self._constant_data = self._constant_unpacker.unpack(data)

        self._start_ns = None
        self._tid = None
        self._pid = None
        self._key = None
        self._trace_tag = None

    @property
    def start_ns(self) -> int:
        if self._start_ns is None:
            cfg = ProfilerConfig()
            start_syscnt = self._constant_data[PythonTracerFuncEnum.START_NS.value]
            self._start_ns = cfg.get_local_time(cfg.get_timestamp_from_syscnt(start_syscnt))
        return self._start_ns

    @property
    def tid(self) -> int:
        if self._tid is None:
            self._tid = self._constant_data[PythonTracerFuncEnum.THREAD_ID.value]
        return self._tid

    @property
    def pid(self) -> int:
        if self._pid is None:
            self._pid = self._constant_data[PythonTracerFuncEnum.PROCESS_ID.value]
        return self._pid

    @property
    def trace_tag(self) -> int:
        if self._trace_tag is None:
            self._trace_tag = self._constant_data[PythonTracerFuncEnum.TRACE_TAG.value]
        return self._trace_tag

    @property
    def key(self) -> int:
        if self._key is None:
            self._key = self._constant_data[PythonTracerFuncEnum.HASH_KEY.value]
        return self._key
