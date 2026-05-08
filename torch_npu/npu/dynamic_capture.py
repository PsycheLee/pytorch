"""Dynamic op-dispatch capture (demo).

Records the sequence of NPU op invocations executed between two points in
Python code, then on replay() invokes the prepared lambdas/thunks directly
from C++ — bypassing Python, the dispatcher, codegen stubs, and (for static
mode) the EXEC_NPU_CMD host-side preparation.

Two capture modes are supported:

``static`` (default)
    Two paths share this mode:

    * **Re-entrant** (preferred) — captured by the EXEC_NPU_CMD_V1 capture
      branch. The lambda holds `workspace_tensor` by value and the
      ReleaseConvertTypes call is deferred to a cleanup hook that runs
      when the trace is destroyed. Trace can be replayed multiple times.
      All captured shape/strides/data_ptr/executor are still frozen.

    * **Single-shot fallback** — captured by the OpCommand-layer hook for
      ops that don't go through EXEC_NPU_CMD (e.g. aclop path). The V1
      lambda is recorded as-is; it calls ReleaseConvertTypes at its end,
      so the entry — and the whole containing trace — is consumed on
      first replay.

    A trace is persistent iff every entry is re-entrant. Use
    ``trace.is_replayable_multiple_times`` to query at runtime.

    Largest host-side savings either way.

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
        """Whether this trace can be replayed more than once.

        Always True for dynamic traces. For static traces it depends on
        whether every captured op went through the EXEC_NPU_CMD_V1
        re-entrant capture branch (which holds workspace_tensor and
        defers ReleaseConvertTypes to a cleanup hook). A single op
        captured at the OpCommand-layer fallback (e.g. aclop path)
        downgrades the whole trace to single-shot.
        """
        if self._handle == 0:
            return False
        return bool(torch_npu._C._npu_op_capture_is_persistent(self._handle))

    def size(self) -> int:
        if self._handle == 0:
            return 0
        return torch_npu._C._npu_op_capture_size(self._handle)

    def __len__(self) -> int:
        return self.size()

    def replay(self) -> bool:
        """Execute every captured op in order. Returns True on success.

        Static persistent / dynamic trace: the trace remains valid for
        subsequent replays.

        Static single-shot trace (mixed with aclop ops): the trace is
        consumed; subsequent calls return False.
        """
        if self._handle == 0:
            return False
        # Query persistence *before* replay — single-shot traces are
        # removed from the pool by the C++ side on successful replay,
        # so a post-replay query would always return False.
        was_persistent = bool(torch_npu._C._npu_op_capture_is_persistent(self._handle))
        ok = torch_npu._C._npu_op_capture_replay(self._handle)
        if ok and not was_persistent:
            # mirror the C++ side's pool removal so subsequent replay()
            # calls short-circuit instead of doing a futile lookup.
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
