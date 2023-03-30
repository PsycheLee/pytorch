import struct

from prof_common_func.constant import Constant


class OpMarkBean:
    TLV_TYPE_DICT = {
        Constant.NAME: 2
    }
    CONSTANT_INDEX_DICT = {
        Constant.TIME_NS: 0,
        Constant.CATEGORY: 1,
        Constant.THREAD_ID: 2,
        Constant.PROCESS_ID: 3
    }
    CONSTANT_STRUCT = "<q3Q"

    def __init__(self, data: str):
        self._origin_data = data
        self._constant_data = struct.unpack(self.CONSTANT_STRUCT, data.get(Constant.CONSTANT_BYTES))

    @property
    def time_us(self) -> float:
        return int(self._constant_data[self.CONSTANT_INDEX_DICT.get(Constant.TIME_NS)]) / 1000.0

    @property
    def name(self) -> str:
        return str(self._origin_data[self.TLV_TYPE_DICT.get(Constant.NAME)])
