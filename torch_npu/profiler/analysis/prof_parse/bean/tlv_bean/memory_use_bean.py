import struct

from torch_npu.profiler.analysis.prof_common_func.constant import Constant


class MemoryUseBean:
    CONSTANT_INDEX_DICT = {
        Constant.PTR: 0,
        Constant.TIME_NS: 1,
        Constant.ALLOC_SIZE: 2,
        Constant.TOTAL_ALLOCATED: 3,
        Constant.TOTAL_RESERVED: 4,
        Constant.DEVICE_TYPE: 5,
        Constant.DEVICE_INDEX: 6,
        Constant.THREAD_ID: 7,
        Constant.PROCESS_ID: 8,
    }
    CONSTANT_STRUCT = "<5qbB2Q"

    def __init__(self, data: dict):
        self._origin_data = data
        self._constant_data = struct.unpack(self.CONSTANT_STRUCT, data.get(Constant.CONSTANT_BYTES))

    @property
    def ptr(self) -> int:
        return int(self._constant_data[self.CONSTANT_INDEX_DICT.get(Constant.PTR)])

    @property
    def time_us(self) -> float:
        return int(self._constant_data[self.CONSTANT_INDEX_DICT.get(Constant.TIME_NS)]) / 1000.0

    @property
    def alloc_size(self) -> int:
        return int(self._constant_data[self.CONSTANT_INDEX_DICT.get(Constant.ALLOC_SIZE)])

    @property
    def total_allocated(self) -> int:
        return int(self._constant_data[self.CONSTANT_INDEX_DICT.get(Constant.TOTAL_ALLOCATED)])

    @property
    def total_reserved(self) -> int:
        return int(self._constant_data[self.CONSTANT_INDEX_DICT.get(Constant.TOTAL_RESERVED)])

    @property
    def device_type(self) -> int:
        return int(self._constant_data[self.CONSTANT_INDEX_DICT.get(Constant.DEVICE_TYPE)])

    @property
    def device_index(self) -> int:
        return int(self._constant_data[self.CONSTANT_INDEX_DICT.get(Constant.DEVICE_INDEX)])

    @property
    def tid(self) -> int:
        return int(self._constant_data[self.CONSTANT_INDEX_DICT.get(Constant.THREAD_ID)])

    @property
    def pid(self) -> int:
        return int(self._constant_data[self.CONSTANT_INDEX_DICT.get(Constant.PROCESS_ID)])
