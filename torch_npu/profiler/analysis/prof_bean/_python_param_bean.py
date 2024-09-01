import struct
from enum import Enum
from typing import List

from .._profiler_config import ProfilerConfig
from ..prof_common_func._constant import Constant

__all__ = []


class PythonParamEnum(Enum):
    KEY = 0


class PythonParamBean:
    TLV_TYPE_DICT = {
        Constant.PARAM: 2,
    }
    CONSTANT_STRUCT = "<Q"

    def __init__(self, data: dict):
        self._origin_data = data
        self._constant_data = struct.unpack(self.CONSTANT_STRUCT, data.get(Constant.CONSTANT_BYTES))
        self._key = int(self._constant_data[PythonParamEnum.KEY.value])
        
        params = self._origin_data.get(self.TLV_TYPE_DICT.get(Constant.PARAM), "").split('}')
        
        self._params: List[str] = []
        for p in params:
            param_list = p.split('|')                   # ModuleParam | OptimizerParam
            if len(param_list) != 2:
                return
            
            if param_list[0]:
                self._params.append(param_list[0])
            else:
                self._params.append(param_list[1])
    
    @property
    def key(self) -> int:
        return self._key
    
    @property
    def params(self) -> str:
        return self._params