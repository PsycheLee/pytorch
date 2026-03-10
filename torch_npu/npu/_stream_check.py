"""
NPU Stream Check Module for Sanitizer.

This module extends PyTorch's CUDA Sanitizer to add record_stream detection
for NPU devices. The implementation is minimal, inheriting from the original
EventHandler and only adding the necessary tracking for record_stream calls.
"""

import sys
import logging
import re
import textwrap
import traceback
import inspect
from dataclasses import dataclass, field

import torch
import torch.cuda._sanitizer as csan
from torch.utils._python_dispatch import TorchDispatchMode
import torch_npu


logger = logging.getLogger(__name__)

# Note that this is only factories that take Tensor as input as they are
# the ones we care about.
FACTORY_FUNCTION_REGEX = re.compile("(new_.*|.*_like)")


# =============================================================================
# Minimal extensions for record_stream detection
# =============================================================================

@dataclass
class NPUTensorInfo(csan.TensorInfo):
    """Extended TensorInfo to track stream usage and record_stream calls.

    Inherits from PyTorch's TensorInfo and adds:
    - allocation_stream: the stream where tensor was first used
    - recorded_streams: streams registered via record_stream
    - used_streams: all streams where tensor has been used
    """
    allocation_stream: int | None = None
    recorded_streams: set[int] = field(default_factory=set)
    used_streams: set[int] = field(default_factory=set)


class MissingRecordStreamError(csan.SynchronizationError):
    """Error for missing record_stream call when tensor is used across streams."""

    def __init__(
        self,
        data_ptr: int,
        allocation_stack_trace: traceback.StackSummary | None,
        allocation_stream: int,
        usage_stream: int,
        usage_access: csan.Access,
        recorded_streams: set[int],
    ):
        self.data_ptr = data_ptr
        self.allocation_stack_trace = allocation_stack_trace
        self.allocation_stream = allocation_stream
        self.usage_stream = usage_stream
        self.usage_access = usage_access
        self.recorded_streams = recorded_streams

    def __str__(self):
        result = textwrap.dedent(
            f"""\
            ============================
            NPUSanitizer detected a missing record_stream call!
            Tensor with data pointer {self.data_ptr} was used on stream {self.usage_stream}
            but was allocated on stream {self.allocation_stream} without calling record_stream.

            This can cause memory corruption if the caching allocator reuses the memory
            before the operation on stream {self.usage_stream} completes.

            Usage during kernel:
            {self.usage_access.operator}
            """
        )
        result += f"With stack trace:\n{''.join(self.usage_access.stack_trace.format())}\n"
        if self.recorded_streams:
            result += f"Streams recorded via record_stream: {self.recorded_streams}\n"
        else:
            result += "No streams were recorded via record_stream.\n"
        if self.allocation_stack_trace:
            result += (
                "Tensor was allocated with stack trace:\n"
                f"{''.join(self.allocation_stack_trace.format())}"
            )
        return result


class NPUEventHandler(csan.EventHandler):
    """Extended EventHandler for NPU with record_stream detection.

    Inherits from PyTorch's EventHandler and adds:
    - Tracking of which stream each tensor was first used on
    - Tracking of record_stream calls
    - Detection of missing record_stream when tensor used on different stream
    """

    def __init__(self, check_record_stream: bool = False) -> None:
        super().__init__()
        self.check_record_stream = check_record_stream
        # Override tensors_accessed with our extended version
        self._npu_tensors_accessed: dict[int, NPUTensorInfo] = {}

    def _handle_kernel_launch(
        self,
        stream: int,
        read_only: set[int],
        read_write: set[int],
        outputs: set[int],
        operator: str,
        tensor_aliases: dict[int, list[str]],
    ) -> list[csan.SynchronizationError]:
        """Override to add record_stream detection on top of data race detection."""
        # First, run the original data race detection
        errors = super()._handle_kernel_launch(
            stream, read_only, read_write, outputs, operator, tensor_aliases
        )

        # Then, check for missing record_stream if enabled
        if self.check_record_stream:
            errors.extend(
                self._check_record_stream_errors(
                    stream, read_only, read_write, outputs, operator, tensor_aliases
                )
            )

        return errors

    def _check_record_stream_errors(
        self,
        stream: int,
        read_only: set[int],
        read_write: set[int],
        outputs: set[int],
        operator: str,
        tensor_aliases: dict[int, list[str]],
    ) -> list[csan.SynchronizationError]:
        """Check for missing record_stream calls."""
        errors = []

        stack_trace = traceback.StackSummary.extract(
            traceback.walk_stack(inspect.currentframe()), lookup_lines=False
        )
        stack_trace.reverse()

        all_accessed = read_only | read_write

        for data_ptr in all_accessed:
            # Ensure tensor info exists
            if data_ptr not in self._npu_tensors_accessed:
                self._npu_tensors_accessed[data_ptr] = NPUTensorInfo(
                    self.tensors_accessed.get_allocation_stack_trace(data_ptr)
                )

            info = self._npu_tensors_accessed[data_ptr]

            # Track stream usage
            info.used_streams.add(stream)

            # Set allocation stream on first use
            if info.allocation_stream is None:
                info.allocation_stream = stream

            # Check if used on different stream without record_stream
            if info.allocation_stream != stream:
                # Check if streams are synchronized
                if not self._are_streams_synchronized(stream, info.allocation_stream):
                    # Check if record_stream was called for this stream
                    if stream not in info.recorded_streams:
                        # Create access info for error
                        access = csan.Access(
                            csan.AccessType.READ if data_ptr in read_only else csan.AccessType.WRITE,
                            self.seq_num,
                            stream,
                            operator,
                            tensor_aliases.get(data_ptr, []),
                            data_ptr in outputs,
                            stack_trace,
                        )
                        errors.append(
                            MissingRecordStreamError(
                                data_ptr,
                                info.allocation_stack_trace,
                                info.allocation_stream,
                                stream,
                                access,
                                info.recorded_streams.copy(),
                            )
                        )

        return errors

    def _are_streams_synchronized(self, stream1: int, stream2: int) -> bool:
        """Check if two streams are synchronized with each other."""
        # Use the parent class's sync tracking
        try:
            # If stream1 has seen stream2's latest seq_num, they are synced
            state1 = self.syncs.current_sync_states.get(stream1, {})
            state2 = self.syncs.current_sync_states.get(stream2, {})
            # Check if either stream has recorded the other
            return state1.get(stream2, -1) >= 0 or state2.get(stream1, -1) >= 0
        except (AttributeError, KeyError):
            return False

    def _handle_record_stream(self, data_ptr: int, stream: int) -> None:
        """Handle a record_stream call."""
        if data_ptr not in self._npu_tensors_accessed:
            self._npu_tensors_accessed[data_ptr] = NPUTensorInfo(
                self.tensors_accessed.get_allocation_stack_trace(data_ptr)
            )
        self._npu_tensors_accessed[data_ptr].recorded_streams.add(stream)


# =============================================================================
# NPU Argument Handler (minimal adaptation from PyTorch's ArgumentHandler)
# =============================================================================

class NPUArgumentHandler:
    """Argument handler for NPU tensors."""

    def __init__(self):
        self.dataptrs_read: set[int] = set()
        self.dataptrs_written: set[int] = set()
        self.tensor_aliases: dict[int, list[str]] = {}
        self.outputs: set[int] = set()

    def _handle_argument(
        self,
        value,
        is_write: bool,
        metadata_only: bool,
        name: str | None = None,
        is_output: bool = False,
    ) -> None:
        if isinstance(value, torch.Tensor) and value.is_npu:
            data_ptr = value.data_ptr() if value.data_ptr() else id(value)
            if is_write:
                self.dataptrs_written.add(data_ptr)
            elif not metadata_only:
                self.dataptrs_read.add(data_ptr)

            self.tensor_aliases.setdefault(data_ptr, [])
            if name is not None:
                self.tensor_aliases[data_ptr].append(name)
            if is_output:
                self.outputs.add(data_ptr)

    def parse_inputs(self, schema, args, kwargs, *, is_factory: bool = False) -> None:
        from torch.cuda._sanitizer import zip_arguments
        for argument, value in zip_arguments(schema, args, kwargs):
            is_write = argument.alias_info is not None and argument.alias_info.is_write
            metadata_only = is_factory or (
                argument.alias_info is not None and not argument.alias_info.is_write
            )
            pytree.tree_map_(
                lambda v: self._handle_argument(
                    v, is_write=is_write, name=argument.name, metadata_only=metadata_only
                ),
                value,
            )

    def parse_outputs(self, schema, outputs, *, is_factory: bool = False) -> None:
        from torch.cuda._sanitizer import zip_arguments
        for res, value in zip(schema.returns, (outputs,)):
            metadata_only = is_factory or (
                res.alias_info is not None and not res.alias_info.is_write
            )
            pytree.tree_map_(
                lambda v: self._handle_argument(
                    v, is_write=True, metadata_only=metadata_only, is_output=True
                ),
                value,
            )


# =============================================================================
# NPU Sanitizer Dispatch Mode
# =============================================================================

class NPUSanitizerDispatchMode(TorchDispatchMode):
    """Dispatch mode for NPU Sanitizer with record_stream detection.

    This class intercepts all NPU kernel launches and checks for:
    1. Data races (unsynchronized access to the same memory)
    2. Missing record_stream calls when tensors are used across streams (optional)
    """

    def __init__(self, event_handler: NPUEventHandler, check_record_stream: bool = False):
        super().__init__()
        self.event_handler = event_handler
        self.args_handler = None
        self.check_record_stream = check_record_stream
        self.npu_adjust_autograd = [
            "adaptive_avg_pool2d", "batch_norm",
            "log_softmax", "nll_loss", "to"
        ]

    def enable_autograd(self, aten_api):
        if aten_api in self.npu_adjust_autograd:
            torch._C._dispatch_tls_set_dispatch_key_excluded(
                torch._C.DispatchKey.AutogradFunctionality, False
            )

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs

        # Handle record_stream separately
        if func.__name__ == "record_stream":
            return self._handle_record_stream(func, args, kwargs)

        is_factory = bool(FACTORY_FUNCTION_REGEX.match(func._schema.name))

        self.args_handler = csan.ArgumentHandler()
        aten_api = func.__name__.split(".")[0]
        self.enable_autograd(aten_api)
        self.parse_inputs(func._schema, args, kwargs, is_factory=is_factory)
        # execute operator
        outputs = func(*args, **kwargs)

        self.parse_outputs(func._schema, outputs, is_factory=is_factory)

        npu_stream = 0
        try:
            npu_stream = torch_npu.npu.current_stream().npu_stream
        except RuntimeError as err:
            logger.info(
                "Failed to get current stream, ignore this kernel launch record. error info is: %s",
                err
            )
            return outputs
        self.check_errors(func, npu_stream)

        return outputs

    def _handle_record_stream(self, func, args, kwargs):
        """Handle record_stream calls to track which streams tensors are recorded on."""
        result = func(*args, **kwargs)

        # Track the record_stream call if feature is enabled
        if self.check_record_stream and len(args) >= 2:
            tensor = args[0]
            stream = args[1]
            if isinstance(tensor, torch.Tensor) and tensor.is_npu:
                data_ptr = tensor.data_ptr() if tensor.data_ptr() else id(tensor)
                stream_id = 0
                if hasattr(stream, 'npu_stream'):
                    stream_id = stream.npu_stream
                elif hasattr(stream, 'stream_ptr'):
                    stream_id = stream.stream_ptr
                self.event_handler._handle_record_stream(data_ptr, stream_id)

        return result

    def parse_inputs(self, schema, args, kwargs, is_factory=False):
        self.args_handler.parse_inputs(schema, args, kwargs, is_factory=is_factory)

    def parse_outputs(self, schema, outputs, is_factory=False):
        self.args_handler.parse_outputs(schema, outputs, is_factory=is_factory)

    def check_errors(self, func, npu_stream):
        errors = self.event_handler._handle_kernel_launch(
            npu_stream,
            self.args_handler.dataptrs_read - self.args_handler.dataptrs_written,
            self.args_handler.dataptrs_written,
            self.args_handler.outputs,
            str(func._schema),
            self.args_handler.tensor_aliases
        )
        if errors:
            for error in errors:
                print(error, file=sys.stderr)
            raise csan.CUDASanitizerErrors(errors)


def apply_sanitizer_patch():
    torch.Tensor.is_cuda = torch.Tensor.is_npu
