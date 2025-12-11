__all__ = [
    "npu_print",
    "npu_create_tagged_event",
    "npu_tagged_event_record",
    "npu_tagged_event_wait",
    "npu_record_tagged_stream",
]

import torch
import torchair


def npu_print(*args, summarize_size=3, tensor_detail=False):
    return torchair.ops.npu_print(*args, summarize_size=summarize_size, tensor_detail=tensor_detail)


def npu_create_tagged_event(tag: str):
    return torchair.ops.npu_create_tagged_event(tag=tag)


def npu_tagged_event_record(event):
    return torchair.ops.npu_tagged_event_record(event=event)


def npu_tagged_event_wait(event):
    return torchair.ops.npu_tagged_event_wait(event=event)


def npu_record_tagged_stream(input: torch.Tensor, tagged_stream: str):
    return torchair.ops.npu_record_tagged_stream(input=input, tagged_stream=tagged_stream)


def wait(tensors: list):
    return torchair.ops.wait(tensors=tensors)