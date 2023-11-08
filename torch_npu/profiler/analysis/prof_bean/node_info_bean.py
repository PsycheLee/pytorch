from decimal import Decimal
from typing import Optional, List


class NodeInfoBean:
    def __init__(self, kernel_list: List):
        self._device_dur = Decimal(0)
        self._device_dur_with_ai_core = Decimal(0)
        self._kernel_list = kernel_list
        self._min_start: Optional[Decimal] = None
        self._max_end: Optional[Decimal] = None
        self._init()

    def _init(self):
        self._device_dur = sum([kernel.dur for kernel in self._kernel_list])
        self._device_dur_with_ai_core = sum([kernel.dur for kernel in self._kernel_list if kernel.is_ai_core])
        self._min_start = min([kernel.ts for kernel in self._kernel_list])
        self._max_end = max([kernel.ts + kernel.dur for kernel in self._kernel_list])

    @property
    def kernel_list(self) -> List:
        return self._kernel_list

    @property
    def device_dur(self) -> Decimal:
        return self._device_dur

    @property
    def device_dur_with_ai_core(self) -> Decimal:
        return self._device_dur_with_ai_core

    @property
    def min_start(self) -> Optional[Decimal]:
        return self._min_start

    @property
    def max_end(self) -> Optional[Decimal]:
        return self._max_end
