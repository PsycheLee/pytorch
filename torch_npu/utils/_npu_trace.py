import logging
from typing import Callable, Generic, List

from typing_extensions import ParamSpec  # Python 3.10+

logger = logging.getLogger(__name__)
P = ParamSpec("P")


class CallbackRegistry(Generic[P]):
    def __init__(self, name: str):
        self.name = name
        self.callback_list: List[Callable[P, None]] = []

    def add_callback(self, cb: Callable[P, None]) -> None:
        self.callback_list.append(cb)

    def fire_callbacks(self, *args: P.args, **kwargs: P.kwargs) -> None:
        for cb in self.callback_list:
            try:
                cb(*args, **kwargs)
            except Exception as e:
                logger.exception(
                    "Exception in callback for %s registered with NPU trace", self.name
                )


NPUEventCreationCallbacks: "CallbackRegistry[int]" = CallbackRegistry(
    "NPU event creation"
)
NPUEventDeletionCallbacks: "CallbackRegistry[int]" = CallbackRegistry(
    "NPU event deletion"
)
NPUEventRecordCallbacks: "CallbackRegistry[int, int]" = CallbackRegistry(
    "NPU event record"
)
NPUEventWaitCallbacks: "CallbackRegistry[int, int]" = CallbackRegistry(
    "NPU event wait"
)
NPUMemoryAllocationCallbacks: "CallbackRegistry[int]" = CallbackRegistry(
    "NPU memory allocation"
)
NPUMemoryDeallocationCallbacks: "CallbackRegistry[int]" = CallbackRegistry(
    "NPU memory deallocation"
)
NPUStreamCreationCallbacks: "CallbackRegistry[int]" = CallbackRegistry(
    "NPU stream creation"
)
NPUDeviceSynchronizationCallbacks: "CallbackRegistry[[]]" = CallbackRegistry(
    "NPU device synchronization"
)
NPUStreamSynchronizationCallbacks: "CallbackRegistry[int]" = CallbackRegistry(
    "NPU stream synchronization"
)
NPUEventSynchronizationCallbacks: "CallbackRegistry[int]" = CallbackRegistry(
    "NPU event synchronization"
)


def register_callback_for_npu_event_creation(cb: Callable[[int], None]) -> None:
    NPUEventCreationCallbacks.add_callback(cb)


def register_callback_for_npu_event_deletion(cb: Callable[[int], None]) -> None:
    NPUEventDeletionCallbacks.add_callback(cb)


def register_callback_for_npu_event_record(cb: Callable[[int, int], None]) -> None:
    NPUEventRecordCallbacks.add_callback(cb)


def register_callback_for_npu_event_wait(cb: Callable[[int, int], None]) -> None:
    NPUEventWaitCallbacks.add_callback(cb)


def register_callback_for_npu_memory_allocation(cb: Callable[[int], None]) -> None:
    NPUMemoryAllocationCallbacks.add_callback(cb)


def register_callback_for_npu_memory_deallocation(cb: Callable[[int], None]) -> None:
    NPUMemoryDeallocationCallbacks.add_callback(cb)


def register_callback_for_npu_stream_creation(cb: Callable[[int], None]) -> None:
    NPUStreamCreationCallbacks.add_callback(cb)


def register_callback_for_npu_device_synchronization(cb: Callable[[], None]) -> None:
    NPUDeviceSynchronizationCallbacks.add_callback(cb)


def register_callback_for_npu_stream_synchronization(
    cb: Callable[[int], None]
) -> None:
    NPUStreamSynchronizationCallbacks.add_callback(cb)


def register_callback_for_npu_event_synchronization(cb: Callable[[int], None]) -> None:
    NPUEventSynchronizationCallbacks.add_callback(cb)
