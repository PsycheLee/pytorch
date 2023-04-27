import struct

from ..prof_common_func.constant import Constant


class TorchOpBean:
    TLV_TYPE_DICT = {
        Constant.OP_NAME: 3,
        Constant.INPUT_SHAPES: 5,
        Constant.INPUT_DTYPES: 4,
        Constant.CALL_STACK: 6,
        Constant.MODULE_HIERARCHY: 7,
        Constant.FLOPS: 8
    }
    CONSTANT_INDEX_DICT = {
        Constant.START_NS: 0,
        Constant.END_NS: 1,
        Constant.SEQUENCE_UNMBER: 2,
        Constant.PROCESS_ID: 3,
        Constant.START_THREAD_ID: 4,
        Constant.END_THREAD_ID: 5,
        Constant.FORWORD_THREAD_ID: 6,
        Constant.IS_ASYNC: 7
    }
    CONSTANT_STRUCT = "<3q4Q?"

    def __init__(self, data: dict):
        self._origin_data = data
        self._constant_data = struct.unpack(self.CONSTANT_STRUCT, data.get(Constant.CONSTANT_BYTES))

    @property
    def pid(self) -> int:
        return int(self._constant_data[self.CONSTANT_INDEX_DICT.get(Constant.PROCESS_ID)])

    @property
    def tid(self) -> int:
        return int(self._constant_data[self.CONSTANT_INDEX_DICT.get(Constant.START_THREAD_ID)])

    @property
    def name(self) -> str:
        return str(self._origin_data.get(self.TLV_TYPE_DICT.get(Constant.OP_NAME)))

    @property
    def ts(self) -> float:
        return int(self._constant_data[self.CONSTANT_INDEX_DICT.get(Constant.START_NS)]) / 1000.0

    @property
    def dur(self) -> float:
        return (int(self._constant_data[self.CONSTANT_INDEX_DICT.get(Constant.END_NS)]) - int(
            self._constant_data[self.CONSTANT_INDEX_DICT.get(Constant.START_NS)])) / 1000.0

    @property
    def args(self: any) -> dict:
        args = {
            Constant.SEQUENCE_UNMBER: int(self._constant_data[self.CONSTANT_INDEX_DICT.get(Constant.SEQUENCE_UNMBER)]),
            Constant.FORWORD_THREAD_ID: int(
                self._constant_data[self.CONSTANT_INDEX_DICT.get(Constant.FORWORD_THREAD_ID)])}
        for type_name, type_id in self.TLV_TYPE_DICT.items():
            if type_name == Constant.OP_NAME:
                continue
            if type_id not in self._origin_data.keys():
                continue
            if type_name in [Constant.INPUT_SHAPES, Constant.INPUT_DTYPES, Constant.CALL_STACK]:
                args[type_name] = self._origin_data.get(type_id).replace(";", ";\r\n")
            else:
                args[type_name] = self._origin_data.get(type_id)
        return args
