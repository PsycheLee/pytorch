import sys
from typing import Optional, Any

import torch
import torch_npu
from torch.cuda._sanitizer import ArgumentHandler
from torch.cuda._sanitizer import CUDASanitizerErrors


def __torch_dispatch__(self, func, types, args=(), kwargs=None):
    if kwargs is None:
        kwargs = {}

    argument_handler = ArgumentHandler()
    argument_handler.parse_inputs(func._schema, args, kwargs)

    outputs = func(*args, **kwargs)

    argument_handler.parse_outputs(outputs)
    errors = self.event_handler._handle_kernel_launch(
        torch_npu.npu.current_stream().npu_stream,
        argument_handler.dataptrs_read - argument_handler.dataptrs_written,
        argument_handler.dataptrs_written,
        argument_handler.outputs,
        func._schema,
        argument_handler.tensor_aliases,
    )
    if errors:
        for error in errors:
            print(error, file=sys.stderr)
        raise CUDASanitizerErrors(errors)

    return outputs


def _handle_argument(
    self,
    value: Any,
    is_write: bool,
    name: Optional[str] = None,
    is_output: bool = False,
) -> None:
    if isinstance(value, torch.Tensor) and value.is_npu:
        data_ptr = value.data_ptr()
        if is_write:
            self.dataptrs_written.add(data_ptr)
        else:
            self.dataptrs_read.add(data_ptr)

        self.tensor_aliases.setdefault(data_ptr, [])
        if name is not None:
            self.tensor_aliases[data_ptr].append(name)
        if is_output:
            self.outputs.add(data_ptr)


def apply_sanitizer_patch():
    torch.cuda._sanitizer.CUDASanitizerDispatchMode.__torch_dispatch__ = __torch_dispatch__
    torch.cuda._sanitizer.ArgumentHandler._handle_argument = _handle_argument
