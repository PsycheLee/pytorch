import struct

from ..prof_common_func.constant import Constant


class OpMarkBean:
    TLV_TYPE_DICT = {
        Constant.NAME: 2
    }
    CONSTANT_INDEX_DICT = {
        Constant.TIME_NS: 0,
        Constant.CATEGORY: 1,
        Constant.CORRELATION_ID: 2,
        Constant.THREAD_ID: 3,
        Constant.PROCESS_ID: 4
    }
    CONSTANT_STRUCT = "<q4Q"

    def __init__(self, data: dict):
        self._origin_data = data
        self._constant_data = struct.unpack(self.CONSTANT_STRUCT, data.get(Constant.CONSTANT_BYTES))

    @property
    def pid(self) -> int:
        return int(self._constant_data[self.CONSTANT_INDEX_DICT.get(Constant.PROCESS_ID)])

    @property
    def tid(self) -> int:
        if int(self._constant_data[self.CONSTANT_INDEX_DICT.get(Constant.CATEGORY)]) > 1:
            return int(self._constant_data[self.CONSTANT_INDEX_DICT.get(Constant.THREAD_ID)])
        return int(self._constant_data[self.CONSTANT_INDEX_DICT.get(Constant.THREAD_ID)])

    @property
    def time_us(self) -> float:
        return int(self._constant_data[self.CONSTANT_INDEX_DICT.get(Constant.TIME_NS)]) / 1000.0

    @property
    def corr_id(self) -> int:
        return int(self._constant_data[self.CONSTANT_INDEX_DICT.get(Constant.CORRELATION_ID)])

    @property
    def name(self) -> str:
        if int(self._constant_data[self.CONSTANT_INDEX_DICT.get(Constant.CATEGORY)]) > 1:
            return "Dequeue@" + str(self._origin_data[self.TLV_TYPE_DICT.get(Constant.NAME)])
        return "Enqueue"

    @property
    def args(self) -> dict:
        return {"correlation_id_1": self.corr_id}

    @property
    def is_enqueue_start(self) -> bool:
        return int(self._constant_data[self.CONSTANT_INDEX_DICT.get(Constant.CATEGORY)]) == 0

    @property
    def is_enqueue_end(self) -> bool:
        return int(self._constant_data[self.CONSTANT_INDEX_DICT.get(Constant.CATEGORY)]) == 1

    @property
    def is_dequeue_start(self) -> bool:
        return int(self._constant_data[self.CONSTANT_INDEX_DICT.get(Constant.CATEGORY)]) == 2

    @property
    def is_dequeue_end(self) -> bool:
        return int(self._constant_data[self.CONSTANT_INDEX_DICT.get(Constant.CATEGORY)]) == 3

