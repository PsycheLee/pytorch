import torch
import torch_npu
import torch.library
from torch.library import Library

from typing import Callable, Optional, Sequence, List

NPU_STREAMS = {}
NPU_EVENTS = {}

# create a library to hold the custom op
npu_stream_lib = Library("npu_stream", "FRAGMENT")  # noqa

def direct_register_custom_op(
    op_name: str,
    op_func: Callable,
    mutates_args: list[str],
    fake_impl: Optional[Callable] = None,
    target_lib: Optional[Library] = None,
    dispatch_key: str = "PrivateUse1",
    tags: tuple[torch.Tag, ...] = (),
):
    """
    `torch.library.custom_op` can have significant overhead because it
    needs to consider complicated dispatching logic. This function
    directly registers a custom op and dispatches it to the CUDA backend.
    See https://gist.github.com/youkaichao/ecbea9ec9fc79a45d2adce1784d7a9a5
    for more details.

    By default, the custom op is registered to the vLLM library. If you
    want to register it to a different library, you can pass the library
    object to the `target_lib` argument.

    IMPORTANT: the lifetime of the operator is tied to the lifetime of the
    library object. If you want to bind the operator to a different library,
    make sure the library object is alive when the operator is used.
    """
    import torch.library
    if hasattr(torch.library, "infer_schema"):
        schema_str = torch.library.infer_schema(op_func,
                                                mutates_args=mutates_args)
    else:
        # for pytorch 2.4
        import torch._custom_op.impl
        schema_str = torch._custom_op.impl.infer_schema(op_func, mutates_args)
    my_lib = target_lib or npu_stream_lib
    my_lib.define(op_name + schema_str, tags=tags)
    my_lib.impl(op_name, op_func, dispatch_key=dispatch_key)
    if fake_impl is not None:
        my_lib._register_fake(op_name, fake_impl)

class StreamResgistrator:
    def __init__(self) -> None:
        pass

    @staticmethod
    def register_npu_stream(stream: torch.npu.Stream, tag: str = '0'):
        NPU_STREAMS[tag] = stream

    @staticmethod
    def register_npu_event(event: torch.npu.Event, tag: str = '0'):
        NPU_EVENTS[tag] = event

def npu_set_stream(
    dependency: Sequence[torch.Tensor], 
    stream_tag: str,
    ) -> List[torch.Tensor]:
    stream = NPU_STREAMS[stream_tag]
    torch_npu.npu.utils.set_stream(stream)
    return dependency

def npu_set_stream_fake(
    dependency: Sequence[torch.Tensor], 
    stream_tag: str,
    ) -> List[torch.Tensor]:
    return [torch.empty_like(d) for d in dependency]

direct_register_custom_op(
    op_name="npu_set_stream",
    op_func=npu_set_stream,
    mutates_args=[],
    fake_impl=npu_set_stream_fake,
    dispatch_key='PrivateUse1'
)

def npu_event_record(
    dependency: Sequence[torch.Tensor], 
    event_tag: str,
    stream_tag: str
    ) -> List[torch.Tensor]:
    event = NPU_EVENTS[event_tag]
    stream = NPU_STREAMS[stream_tag]
    event.record(stream)
    return dependency

def npu_event_record_fake(
    dependency: Sequence[torch.Tensor], 
    event_tag: str,
    stream_tag: str
    ) -> List[torch.Tensor]:
    return [torch.empty_like(d) for d in dependency]

direct_register_custom_op(
    op_name="npu_event_record",
    op_func=npu_event_record,
    mutates_args=[],
    fake_impl=npu_event_record_fake,
    dispatch_key='PrivateUse1'
)

def npu_event_wait(
    dependency: Sequence[torch.Tensor], 
    event_tag: str,
    ) -> List[torch.Tensor]:
    event = NPU_EVENTS[event_tag]
    event.wait()
    return dependency

def npu_event_wait_fake(
    dependency: Sequence[torch.Tensor], 
    event_tag: str,
    ) -> List[torch.Tensor]:
    return [torch.empty_like(d) for d in dependency]

direct_register_custom_op(
    op_name="npu_event_wait",
    op_func=npu_event_wait,
    mutates_args=[],
    fake_impl=npu_event_wait_fake,
    dispatch_key='PrivateUse1'
)

def graph_break(
    dependency: Sequence[torch.Tensor], 
    ) -> List[torch.Tensor]:
    return dependency

def graph_break_fake(
    dependency: Sequence[torch.Tensor], 
    ) -> List[torch.Tensor]:
    return [torch.empty_like(d) for d in dependency]

utils_lib = Library("npu_utils", "FRAGMENT")  # noqa

direct_register_custom_op(
    op_name="graph_break",
    op_func=graph_break,
    mutates_args=[],
    target_lib=utils_lib,
    fake_impl=graph_break_fake,
    dispatch_key='PrivateUse1'
)

def npu_wait_stream(
    dependency: Sequence[torch.Tensor], 
    stream1_tag: str,
    stream2_tag: str,
    ) -> List[torch.Tensor]:
    stream1 = NPU_STREAMS[stream1_tag]
    stream2 = NPU_STREAMS[stream2_tag]
    stream1.wait_stream(stream2)
    return dependency

def npu_wait_stream_fake(
    dependency: Sequence[torch.Tensor], 
    stream1_tag: str,
    stream2_tag: str,
    ) -> List[torch.Tensor]:
    return [torch.empty_like(d) for d in dependency]

direct_register_custom_op(
    op_name="npu_wait_stream",
    op_func=npu_wait_stream,
    mutates_args=[],
    fake_impl=npu_wait_stream_fake,
    dispatch_key='PrivateUse1'
)


def graph_break(
    *args
):
    outputs = []
    for inp in args:
        outputs.append(torch.ops.npu_utils.graph_break(inp))
    return outputs