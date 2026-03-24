"""Auto-enable API for Validator.

Provides a minimal-intrusion interface that separates **hook installation**
(compile-time) from **I/O capture** (runtime), giving full control over
what to validate — forward only, forward + backward, or a specific
training step.

Usage::

    import validator

    validator.enable()

    # ... framework code: torch.compile + warmup forward happen deep inside ...

    with validator.capture():
        output = compiled_model(x)
        loss = criterion(output, target)
        loss.backward()

    report = validator.report()
    validator.disable()

All compile-time hooks (aot_module_simplified, GraphLowering, run_node,
define_kernel) and validation logic (match, re-execute, compare) are
delegated to ``PrecisionSession`` — this module contains zero duplicated
logic.
"""

from __future__ import annotations

import atexit
import os
from contextlib import contextmanager
from typing import Any, TYPE_CHECKING

from validator.schema import Patcher, ValidationReport, _GLOBAL_CTX

if TYPE_CHECKING:
    from validator.session import PrecisionSession
    from validator.captors import IOCaptor
    from validator.report import Reporter


# ======================================================================
# Global state
# ======================================================================

class _State:
    """Mutable global singleton for the auto-enable API."""

    def __init__(self):
        self.enabled: bool = False
        self.session: PrecisionSession | None = None
        self.captor: IOCaptor | None = None
        self.captor_patcher: Patcher = Patcher()
        self.last_report: ValidationReport | None = None
        self._atexit_registered: bool = False

    def reset(self):
        self.__init__()


_STATE = _State()


# ======================================================================
# Public API
# ======================================================================

def enable(
    accelerator: str | Any | None = None,
    *,
    atol: float = 1e-5,
    rtol: float = 1e-5,
    reporters: list[Reporter] | None = None,
    verbose: bool = False,
    cpu_offload: bool = False,
    dump_dir: str | None = None,
) -> None:
    """Install all compile-time hooks globally.

    After this call, any ``torch.compile`` invocation will be automatically
    instrumented: compile-time metadata is extracted (subgraph info, buffer
    mappings, kernel metadata).  Eager reference values are computed lazily
    at validation time to reduce peak GPU memory usage.

    I/O capture is **not** activated by this call — use ``capture()`` or
    ``start_capture()`` to control when runtime kernel I/O is recorded.

    Args:
        accelerator: Backend name (``"gpu_triton"``, ``"npu_triton"``, ...),
            a ``BackendAdapter`` instance, or ``None`` for auto-detection.
        atol: Absolute tolerance for ``torch.allclose``.
        rtol: Relative tolerance for ``torch.allclose``.
        reporters: Reporter instances.  Default: ``[ConsoleReporter()]``.
        verbose: Enable detailed debug output (same as ``VALIDATOR_DEBUG=1``).
        cpu_offload: If True, captured tensors and saved graph inputs are
            moved to CPU immediately, reducing GPU memory during execution.
        dump_dir: If set, failed kernel I/O data (eager inputs/outputs and
            captured outputs) will be saved to this directory as ``.pt`` files.
    """
    state = _STATE
    if state.enabled:
        print("[VALIDATOR] Already enabled — call validator.disable() first.")
        return

    from validator.session import PrecisionSession

    session = PrecisionSession(
        accelerator=accelerator,
        atol=atol,
        rtol=rtol,
        reporters=reporters,
        verbose=verbose,
        cpu_offload=cpu_offload,
        dump_dir=dump_dir,
    )
    session.__enter__()

    captor = session._accelerator.create_io_captor(cpu_offload=cpu_offload)
    captor.reset()
    captor.active = False
    if not captor.install(state.captor_patcher):
        print("[Validator] Warning: failed to install I/O captor")

    state.session = session
    state.captor = captor
    state.enabled = True

    print(
        f"[Validator] Enabled — accelerator={session._accelerator.name}, "
        f"atol={atol}, rtol={rtol}"
        f"{', cpu_offload=True' if cpu_offload else ''}"
    )


def disable() -> None:
    """Remove all Validator hooks and clean up global state."""
    state = _STATE
    if not state.enabled:
        return

    if state.captor is not None:
        state.captor.active = False
    _GLOBAL_CTX.capture_active = False
    state.captor_patcher.restore()

    if state.session is not None:
        state.session.__exit__(None, None, None)

    state.reset()
    print("[Validator] Disabled — all hooks removed.")


@contextmanager
def capture():
    """Context manager that activates I/O capture for its duration.

    All kernel executions (forward and backward) within this scope are
    recorded.  Use ``validator.report()`` afterwards to run validation.

    Each call resets previous capture data.

    Example::

        with validator.capture():
            output = compiled_model(x)
            loss = criterion(output, target)
            loss.backward()

        report = validator.report()
    """
    state = _STATE
    if not state.enabled or state.captor is None:
        raise RuntimeError(
            "Validator is not enabled — call Validator.enable() first."
        )
    state.captor.reset()
    state.captor.active = True
    _GLOBAL_CTX.capture_active = True
    state.last_report = None
    try:
        yield
    finally:
        state.captor.active = False
        _GLOBAL_CTX.capture_active = False


def start_capture() -> None:
    """Activate I/O capture (non-context-manager variant).

    All kernel executions after this call are recorded until
    ``stop_capture()`` is called.  Resets previous capture data.

    Prefer ``capture()`` when possible; use this when the capture
    scope cannot be expressed as a ``with`` block.
    """
    state = _STATE
    if not state.enabled or state.captor is None:
        raise RuntimeError(
            "Validator is not enabled — call validator.enable() first."
        )
    state.captor.reset()
    state.captor.active = True
    _GLOBAL_CTX.capture_active = True
    state.last_report = None


def stop_capture() -> None:
    """Deactivate I/O capture (pair with ``start_capture()``)."""
    state = _STATE
    if state.captor is not None:
        state.captor.active = False
    _GLOBAL_CTX.capture_active = False


def report() -> ValidationReport | None:
    """Run validation on captured data and return the report.

    Must be called after a ``capture()`` / ``start_capture()`` +
    ``stop_capture()`` cycle that recorded at least one kernel execution.

    Returns ``None`` if no captures are available.
    """
    state = _STATE
    if not state.enabled or state.session is None:
        print("[Validator] Not enabled — call validator.enable() first.")
        return None

    if state.last_report is not None:
        return state.last_report

    if state.captor is None or not state.captor.captures:
        print(
            "[Validator] No captures available — use validator.capture() "
            "or validator.start_capture() around your model execution."
        )
        return None

    state.last_report = state.session.validate_captures(state.captor)
    return state.last_report


# ======================================================================
# Environment-variable auto-enable
# ======================================================================

def _auto_enable_from_env() -> None:
    """Called from ``__init__.py`` when ``VALIDATOR_ENABLE=1`` is set.

    Installs hooks, activates capture globally, and registers an
    ``atexit`` handler to print the report when the process exits.
    """
    verbose = os.environ.get("VALIDATOR_DEBUG", "0") in ("1", "true", "True", "yes")
    enable(verbose=verbose)
    start_capture()

    def _atexit_report():
        try:
            report()
            disable()
        except Exception:
            pass

    if not _STATE._atexit_registered:
        atexit.register(_atexit_report)
        _STATE._atexit_registered = True
