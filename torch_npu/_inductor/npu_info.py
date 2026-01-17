from enum import Enum

from torch_npu.npu._backends import get_soc_version

class NPUVersion(str, Enum):
    A5 = "A5"
    A3 = "A3"
    A2 = "A2"
    UNKNOWN = "UNKNOWN"
    
    def __str__(self):
        return self.value 


def get_npu_version() -> NPUVersion:
    if  get_soc_version() >= 250:
        return NPUVersion.A5
    else:
        return NPUVersion.UNKNOWN