"""Dynamic op-dispatch capture (demo).

Captures the sequence of ACL op invocations triggered between two points in
Python code, then replays them by directly invoking the prepared lambdas in
C++ — bypassing Python, the dispatcher, codegen stubs, and the EXEC_NPU_CMD
host-side preparation (ConvertTypes / GetWorkspaceSize / workspace alloc).

Single-shot: each captured trace can only be replayed once. The captured
lambdas (built by EXEC_NPU_CMD_V1) call ReleaseConvertTypes() at the end,
freeing the aclTensor pack — replaying twice would be use-after-free.

Recommended runtime configuration for measurement::

    TASK_QUEUE_ENABLE=0   # disable async worker so timings reflect real
                          # host-side dispatch cost, not just enqueue cost.

Usage::

    import torch_npu

    with torch_npu.npu.dynamic_capture() as trace:
        # any sequence of NPU op calls; outputs are NOT computed here.
        out = a + b
        out = out * 2
    # trace.size() == 2

    trace.replay()  # actually executes the captured ops
    # `out` now holds the result.
"""

from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

import torch_npu


__all__ = ["DynamicCaptureTrace", "dynamic_capture", "is_capturing"]


class DynamicCaptureTrace:
    """Handle to a captured op sequence. Owns a C++ trace identified by a
    monotonic int handle. Single-shot — calling replay() consumes the trace.
    """

    __slots__ = ("_handle",)

    def __init__(self, handle: int) -> None:
        # handle == 0 means "empty trace" (nothing was captured).
        self._handle = int(handle)

    @property
    def handle(self) -> int:
        return self._handle

    def size(self) -> int:
        if self._handle == 0:
            return 0
        return torch_npu._C._npu_op_capture_size(self._handle)

    def __len__(self) -> int:
        return self.size()

    def replay(self) -> bool:
        """Execute every captured op in order. Returns True on success.

        After a successful replay the trace is consumed and subsequent
        calls return False.
        """
        if self._handle == 0:
            return False
        ok = torch_npu._C._npu_op_capture_replay(self._handle)
        if ok:
            # mark as consumed locally so size() and __del__ short-circuit.
            self._handle = 0
        return bool(ok)

    def discard(self) -> None:
        """Drop the trace without executing it. Idempotent."""
        if self._handle == 0:
            return
        torch_npu._C._npu_op_capture_discard(self._handle)
        self._handle = 0

    def __del__(self) -> None:
        # If the user forgot to replay or discard, leak the trace silently
        # rather than running ACL inside __del__ (which is unsafe at
        # interpreter teardown). The traces hold ConvertTypes-allocated
        # aclTensor packs; the cost is bounded.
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
def dynamic_capture() -> Iterator[DynamicCaptureTrace]:
    """Context manager that captures the NPU op-dispatch sequence executed
    inside its body.

    Inside the block, op calls do NOT execute on the device — they are
    recorded for later replay. Output tensors will contain undefined data
    until ``trace.replay()`` is called.

    Yields a :class:`DynamicCaptureTrace` whose ``handle`` is filled in on
    exit. Accessing ``size()``/``replay()``/``discard()`` before the block
    has exited is undefined.
    """
    if is_capturing():
        raise RuntimeError(
            "dynamic_capture: already inside a capture region on this thread"
        )
    torch_npu._C._npu_op_capture_start()
    trace = DynamicCaptureTrace(handle=0)
    try:
        yield trace
    finally:
        handle = torch_npu._C._npu_op_capture_end()
        trace._handle = int(handle)
