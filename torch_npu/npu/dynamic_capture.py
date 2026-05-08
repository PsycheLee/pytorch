"""Dynamic op-dispatch capture (demo).

Records the sequence of NPU op invocations executed between two points in
Python code, then on replay() invokes the prepared lambdas/thunks directly
from C++ — bypassing Python, the dispatcher, codegen stubs, and (for static
mode) the EXEC_NPU_CMD host-side preparation.

Two capture modes are supported:

``static`` (default)
    Hook in OpCommand::RunOpApi*, capture the V1 lambda directly.
    shape/strides/data_ptr/executor are frozen at capture time. Single-shot
    — the V1 lambda calls ReleaseConvertTypes() at the end, so a static
    trace is consumed on first replay. Largest host-side savings.

``dynamic``
    Hook in EXEC_NPU_CMD (above ConvertTypes), capture a replayer thunk
    that holds the original at::Tensor / Scalar / ... by value. Each
    replay re-runs CopyTypesV2 / GetWorkspaceSize / opApiFunc against the
    *current* state of those tensors, so in-place shape and data changes
    propagate. Trace is reusable.

Recommended for measurement::

    TASK_QUEUE_ENABLE=0   # disable async worker so timings reflect real
                          # host-side dispatch cost (only affects static mode;
                          # dynamic mode always runs synchronously on replay).

Usage::

    import torch_npu

    # static mode — single-shot replay, max host savings
    with torch_npu.npu.dynamic_capture() as trace:
        out = a + b
        out = out * 2
    trace.replay()      # only call once

    # dynamic mode — multi-shot replay, follows in-place tensor mutation
    with torch_npu.npu.dynamic_capture(mode="dynamic") as trace:
        out = a + b
        out = out * 2
    trace.replay(); trace.replay()    # works
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch_npu


__all__ = ["DynamicCaptureTrace", "dynamic_capture", "is_capturing"]


_MODE_STATIC = 1
_MODE_DYNAMIC = 2

_VALID_MODES = ("static", "dynamic")


def _mode_to_int(mode: str) -> int:
    if mode == "static":
        return _MODE_STATIC
    if mode == "dynamic":
        return _MODE_DYNAMIC
    raise ValueError(
        f"dynamic_capture: unknown mode {mode!r}; expected one of {_VALID_MODES}"
    )


class DynamicCaptureTrace:
    """Handle to a captured op sequence.

    A static trace is single-shot (consumed on first replay); a dynamic
    trace can be replayed multiple times and reflects the current state of
    its captured tensors on every replay.
    """

    __slots__ = ("_handle", "_mode")

    def __init__(self, handle: int, mode: str = "static") -> None:
        self._handle = int(handle)
        self._mode = mode

    @property
    def handle(self) -> int:
        return self._handle

    @property
    def mode(self) -> str:
        return self._mode

    @property
    def is_replayable_multiple_times(self) -> bool:
        return self._mode == "dynamic"

    def size(self) -> int:
        if self._handle == 0:
            return 0
        return torch_npu._C._npu_op_capture_size(self._handle)

    def __len__(self) -> int:
        return self.size()

    def replay(self) -> bool:
        """Execute every captured op in order. Returns True on success.

        Static trace: after a successful replay the trace is consumed and
        subsequent calls return False.

        Dynamic trace: the trace remains valid; each call re-executes the
        thunks against the current state of the captured tensors.
        """
        if self._handle == 0:
            return False
        ok = torch_npu._C._npu_op_capture_replay(self._handle)
        if ok and self._mode == "static":
            # static is single-shot — mirror the C++ side's pool removal.
            self._handle = 0
        return bool(ok)

    def discard(self) -> None:
        """Drop the trace without executing it. Idempotent."""
        if self._handle == 0:
            return
        torch_npu._C._npu_op_capture_discard(self._handle)
        self._handle = 0

    def __del__(self) -> None:
        # Don't run ACL inside __del__ (interpreter teardown is unsafe).
        # Static traces leak the captured aclTensor packs if the user
        # never replayed/discarded; dynamic traces hold at::Tensor copies
        # that are freed naturally with the trace. The leak is bounded.
        if self._handle != 0:
            try:
                torch_npu._C._npu_op_capture_discard(self._handle)
            except Exception:
                pass
            self._handle = 0


def is_capturing() -> bool:
    """True iff the current thread is inside a dynamic_capture region."""
    return bool(torch_npu._C._npu_op_capture_is_active())


@contextmanager
def dynamic_capture(mode: str = "static") -> Iterator[DynamicCaptureTrace]:
    """Context manager that captures the NPU op-dispatch sequence executed
    inside its body.

    Parameters
    ----------
    mode : {"static", "dynamic"}, default "static"
        See module docstring for the trade-offs between modes.
    """
    if mode not in _VALID_MODES:
        raise ValueError(
            f"dynamic_capture: unknown mode {mode!r}; expected one of {_VALID_MODES}"
        )
    if is_capturing():
        raise RuntimeError(
            "dynamic_capture: already inside a capture region on this thread"
        )
    torch_npu._C._npu_op_capture_start(_mode_to_int(mode))
    trace = DynamicCaptureTrace(handle=0, mode=mode)
    try:
        yield trace
    finally:
        handle = torch_npu._C._npu_op_capture_end()
        trace._handle = int(handle)
