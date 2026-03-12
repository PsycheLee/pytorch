import sys
import logging
import re
import functools
import textwrap
import traceback
import inspect
from dataclasses import dataclass, field

import torch
import torch.cuda._sanitizer as csan
from torch.utils import _pytree as pytree
from torch.utils._python_dispatch import TorchDispatchMode
import torch_npu


logger = logging.getLogger(__name__)

# Note that this is only factories that take Tensor as input as they are
# the ones we care about.
FACTORY_FUNCTION_REGEX = re.compile("(new_.*|.*_like)")


@dataclass
class NPUTensorInfo(csan.TensorInfo):
    """Extended TensorInfo to track stream usage and record_stream calls."""
    allocation_stream: int | None = None
    recorded_streams: set[int] = field(default_factory=set)
    used_streams: set[int] = field(default_factory=set)


class MissingRecordStreamError(csan.SynchronizationError):
    """Error for missing record_stream call when tensor is used across streams.
    
    record_stream is needed when:
    1. A tensor is used on a different stream than where it was allocated
    2. AND the creation stream has NOT been synchronized to wait for the usage stream
    
    According to PyTorch docs, record_stream is NOT needed if:
    - creation_stream.wait_stream(usage_stream) has been called before deallocation
    - This ensures the creation stream waits for usage stream to complete
    """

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
            NPUSanitizer detected a potential missing record_stream call!
            Tensor with data pointer {self.data_ptr} was used on stream {self.usage_stream}
            but was allocated on stream {self.allocation_stream}.

            This can cause memory corruption if:
            1. The tensor is deallocated (or goes out of scope) on stream {self.allocation_stream}
            2. The caching allocator reuses the memory on stream {self.allocation_stream}
            3. But the operation on stream {self.usage_stream} hasn't completed yet

            Solutions:
            Option A: Call tensor.record_stream(usage_stream) to let the allocator know
            Option B: Ensure creation_stream.wait_stream(usage_stream) is called before
                      the tensor is deallocated (per PyTorch docs)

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

    Inherits from PyTorch's EventHandler and adds record_stream tracking.
    """

    def __init__(self, check_record_stream: bool = False) -> None:
        super().__init__()
        self.check_record_stream = check_record_stream
        self._npu_tensors_accessed: dict[int, NPUTensorInfo] = {}
        # Track streams that have explicitly waited for other streams via wait_stream
        # Key: stream_id, Value: set of streams it has waited for
        self._explicit_wait_streams: dict[int, set[int]] = {}

    def _handle_stream_wait(self, waiting_stream: int, target_stream: int) -> None:
        """Track explicit wait_stream calls.
        
        This is called when usage_stream.wait_stream(creation_stream) is invoked.
        It indicates the user is aware of cross-stream usage and might set up
        proper synchronization before deallocating.
        """
        if waiting_stream not in self._explicit_wait_streams:
            self._explicit_wait_streams[waiting_stream] = set()
        self._explicit_wait_streams[waiting_stream].add(target_stream)

    def _handle_memory_allocation(self, data_ptr: int) -> None:
        """Override to record allocation stream at allocation time."""
        # Call parent implementation
        super()._handle_memory_allocation(data_ptr)
        
        # Record the current stream as allocation stream
        if self.check_record_stream:
            if data_ptr not in self._npu_tensors_accessed:
                self._npu_tensors_accessed[data_ptr] = NPUTensorInfo(
                    self.tensors_accessed.get_allocation_stack_trace(data_ptr)
                )
            # Record allocation stream at allocation time
            try:
                current_stream = int(torch_npu.npu.current_stream().npu_stream)
                self._npu_tensors_accessed[data_ptr].allocation_stream = current_stream
            except RuntimeError:
                pass  # Ignore if can't get current stream

    def _handle_kernel_launch(
        self,
        stream: int,
        read_only: set[int],
        read_write: set[int],
        outputs: set[int],
        operator: str,
        tensor_aliases: dict[int, list[str]],
    ) -> list[csan.SynchronizationError]:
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
        """Check for missing record_stream calls.
        
        record_stream is needed when:
        1. A tensor is used on a different stream than where it was allocated
        2. AND the creation stream has NOT been synchronized to wait for the usage stream
        
        According to PyTorch docs:
        "You can safely use tensors allocated on side streams without record_stream;
        you must manually ensure that any non-creation stream uses of a tensor are
        synced back to the creation stream before you deallocate the tensor."
        
        So record_stream is NOT needed ONLY if:
        - creation_stream.wait_stream(usage_stream) has been called
        - This ensures the creation stream waits for usage stream to complete
        
        IMPORTANT: 
        - usage_stream.wait_stream(creation_stream) does NOT replace record_stream!
          It only resolves data race, but doesn't guarantee memory safety.
        - torch_npu.npu.synchronize() is a device-level sync, it does NOT replace
          creation_stream.wait_stream(usage_stream) for memory safety purposes.
        """
        errors = []

        stack_trace = traceback.StackSummary.extract(
            traceback.walk_stack(inspect.currentframe()), lookup_lines=False
        )
        stack_trace.reverse()

        all_accessed = read_only | read_write

        for data_ptr in all_accessed:
            # Ensure tensor info exists (should already exist from allocation)
            if data_ptr not in self._npu_tensors_accessed:
                self._npu_tensors_accessed[data_ptr] = NPUTensorInfo(
                    self.tensors_accessed.get_allocation_stack_trace(data_ptr)
                )

            info = self._npu_tensors_accessed[data_ptr]
            info.used_streams.add(stream)

            # allocation_stream should have been set at allocation time
            # If not set (e.g., tensor created before sanitizer enabled), skip check
            if info.allocation_stream is None:
                continue

            # Check if used on different stream without record_stream
            if info.allocation_stream != stream:
                if stream not in info.recorded_streams:
                    # Check if creation stream has been synced to wait for usage stream
                    # Only THIS can replace record_stream
                    if self._is_creation_stream_synced_to_usage(
                        info.allocation_stream, stream
                    ):
                        # Creation stream already waits for usage stream, no need for record_stream
                        continue
                    
                    # Check if usage stream has waited for creation stream
                    # If so, data race is resolved, user might set up sync later
                    # Don't report error to avoid false positives
                    if self._is_usage_stream_synced_to_creation(
                        info.allocation_stream, stream
                    ):
                        # Usage stream has waited for creation stream
                        # User might call creation_stream.wait_stream(usage_stream) later
                        continue
                    
                    # No proper synchronization, report error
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

    def _is_creation_stream_synced_to_usage(
        self, creation_stream: int, usage_stream: int
    ) -> bool:
        """Check if creation stream has been synchronized to wait for usage stream.
        
        This means: creation_stream.wait_stream(usage_stream) or equivalent was called.
        
        Only THIS can replace record_stream because:
        - When tensor is deallocated on creation_stream
        - The creation_stream will wait for usage_stream to complete
        - So memory won't be reused prematurely
        """
        try:
            creation_state = self.syncs.current_sync_states.get(creation_stream, {})
            return creation_state.get(usage_stream, -1) >= 0
        except (AttributeError, KeyError):
            return False

    def _is_usage_stream_synced_to_creation(
        self, creation_stream: int, usage_stream: int
    ) -> bool:
        """Check if usage stream has EXPLICITLY waited for creation stream via wait_stream.
        
        Note: wait_event does NOT count here. We only consider explicit wait_stream calls.
        This is because:
        - wait_stream(creation_stream) explicitly shows user knows about cross-stream usage
        - wait_event is just implicit synchronization, might only be for data race
        
        If true, user is aware of cross-stream usage and might set up proper sync
        before deallocating. So we don't report error to avoid false positives.
        """
        # Check if usage_stream has explicitly waited for creation_stream via wait_stream
        if usage_stream in self._explicit_wait_streams:
            return creation_stream in self._explicit_wait_streams[usage_stream]
        return False


    def _handle_record_stream(self, data_ptr: int, stream: int) -> None:
        """Handle a record_stream call (from C++ layer)."""
        if data_ptr not in self._npu_tensors_accessed:
            self._npu_tensors_accessed[data_ptr] = NPUTensorInfo(
                self.tensors_accessed.get_allocation_stack_trace(data_ptr)
            )
        self._npu_tensors_accessed[data_ptr].recorded_streams.add(stream)


class NPUArgumentHandler:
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
                functools.partial(
                    self._handle_argument,
                    is_write=is_write,
                    name=argument.name,
                    metadata_only=metadata_only,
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
                functools.partial(
                    self._handle_argument,
                    is_write=True,
                    metadata_only=metadata_only,
                    is_output=True,
                ),
                value,
            )


class NPUSanitizerDispatchMode(TorchDispatchMode):

    def __init__(self, event_handler: csan.EventHandler, check_record_stream: bool = False):
        super().__init__()
        self.event_handler = event_handler
        self.args_handler = None
        self.check_record_stream = check_record_stream
        self.npu_adjust_autograd = [
            "adaptive_avg_pool2d", "batch_norm",
            "log_softmax", "nll_loss", "to"
        ]
        # Monkey-patch wait_stream to track explicit calls
        self._original_wait_stream = None
        if check_record_stream:
            self._patch_wait_stream()

    def _patch_wait_stream(self):
        """Monkey-patch Stream.wait_stream to track explicit calls."""
        import torch_npu.npu.streams as streams
        
        original_wait_stream = streams.Stream.wait_stream
        self._original_wait_stream = original_wait_stream
        event_handler = self.event_handler
        
        def patched_wait_stream(self, stream):
            # Track the explicit wait_stream call
            if hasattr(event_handler, '_handle_stream_wait'):
                try:
                    waiting_stream = int(self.npu_stream)
                    target_stream = int(stream.npu_stream)
                    event_handler._handle_stream_wait(waiting_stream, target_stream)
                except Exception:
                    pass
            # Call original method
            return original_wait_stream(self, stream)
        
        streams.Stream.wait_stream = patched_wait_stream

    def _unpatch_wait_stream(self):
        """Restore original wait_stream method."""
        if self._original_wait_stream is not None:
            import torch_npu.npu.streams as streams
            streams.Stream.wait_stream = self._original_wait_stream
            self._original_wait_stream = None

    def __del__(self):
        try:
            self._unpatch_wait_stream()
        except Exception:
            pass

    def enable_autograd(self, aten_api):
        if aten_api in self.npu_adjust_autograd:
            torch._C._dispatch_tls_set_dispatch_key_excluded(torch._C.DispatchKey.AutogradFunctionality, False)

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = {} if kwargs is None else kwargs

        # Special handling for record_stream - don't treat it as a regular kernel
        func_name = func.__name__ if hasattr(func, '__name__') else str(func)
        if "record_stream" in func_name:
            return self._handle_record_stream_op(func, args, kwargs)

        is_factory = bool(FACTORY_FUNCTION_REGEX.match(func._schema.name))

        self.args_handler = NPUArgumentHandler()
        aten_api = func.__name__.split(".")[0]
        self.enable_autograd(aten_api)
        self.parse_inputs(func._schema, args, kwargs, is_factory=is_factory)
        # execute operator
        outputs = func(*args, **kwargs)

        self.parse_outputs(func._schema, outputs, is_factory=is_factory)

        npu_stream = 0
        try:
            npu_stream = int(torch_npu.npu.current_stream().npu_stream)
        except RuntimeError as err:
            logger.info(
                "Failed to get current stream, ignore this kernel launch record. error info is: %s",
                err
            )
            return outputs
        self.check_errors(func, npu_stream)

        return outputs

    def _handle_record_stream_op(self, func, args, kwargs):
        """Handle record_stream operator - track which streams tensors are recorded on.
        
        This is called when tensor.record_stream(stream) is invoked.
        We need to record this without treating it as a kernel launch.
        
        IMPORTANT: record_stream should NOT trigger any error detection.
        It's just a metadata operation to tell the allocator about stream usage.
        """
        # Track the record_stream call BEFORE executing the actual operation
        # to avoid any potential issues with the operation itself
        if self.check_record_stream and len(args) >= 2:
            tensor = args[0]
            stream = args[1]
            if isinstance(tensor, torch.Tensor) and tensor.is_npu:
                try:
                    data_ptr = tensor.data_ptr() if tensor.data_ptr() else id(tensor)
                    stream_id = 0
                    if stream is not None:
                        if hasattr(stream, 'npu_stream'):
                            stream_id = int(stream.npu_stream)  # Ensure it's an int
                        elif hasattr(stream, 'stream_ptr'):
                            stream_id = int(stream.stream_ptr)  # Ensure it's an int
                    # Record that this tensor has been registered for this stream
                    self.event_handler._handle_record_stream(data_ptr, stream_id)
                except Exception as e:
                    # Log the error but don't fail
                    logger.warning(f"Failed to track record_stream: {e}")
        
        # Execute the actual record_stream operation
        result = func(*args, **kwargs)
        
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
