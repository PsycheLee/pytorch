import struct
from enum import Enum
from ..prof_common_func._constant import Constant

__all__ = []


class PythonTracerHashEnum(Enum):
    KEY = 0


class PythonTracerHashBean:

    CONSTANT_STRUCT = "<Q"
    _constant_unpacker = struct.Struct(CONSTANT_STRUCT)
    TLV_TYPE_DICT = {
        Constant.VALUE: 1
    }

    _VALUE_ID = TLV_TYPE_DICT[Constant.VALUE]

    def __init__(self, data: dict):
        self._origin_data = data
        self._constant_data = self._constant_unpacker.unpack(data.get(Constant.CONSTANT_BYTES))

        self._key = None
        self._value = None

    @property
    def key(self) -> int:
        if self._key is None:
            self._key = self._constant_data[PythonTracerHashEnum.KEY.value]
        return self._key

    @property
    def value(self) -> str:
        if self._value is None:
            self._value = self._origin_data.get(self._VALUE_ID, "")
        return self._value
