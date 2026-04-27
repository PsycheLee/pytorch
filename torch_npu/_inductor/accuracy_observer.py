from typing import Any, Callable, Dict, Optional


_observer = None
_references: Dict[str, Dict[str, Any]] = {}
_ir_patch_installed = False
UNHANDLED = object()


def _call_optional(obj, name: str, *args, **kwargs):
    fn = getattr(obj, name, None)
    if fn is None:
        return None
    return fn(*args, **kwargs)


def register_accuracy_observer(observer):
    """
    Register an external online accuracy observer.

    The observer may implement:
      - wants_reference_graph(ctx) -> bool
      - on_reference_graph(ctx, reference) -> None
      - run_kernel(ctx, reference, args, kwargs, run_actual) -> Any
      - before_kernel_run(ctx, reference, args, kwargs) -> Any
      - after_kernel_run(ctx, reference, args, kwargs, result, state) -> None
    """
    global _observer
    old_observer = _observer
    _observer = observer
    if observer is not None:
        try:
            from . import config as npu_config
            npu_config.trace_fx_graph = True
        except Exception:
            pass
        ensure_reference_graph_support()
    return old_observer


def get_accuracy_observer():
    return _observer


def is_accuracy_enabled() -> bool:
    return _observer is not None


def ensure_reference_graph_support() -> None:
    global _ir_patch_installed
    if _ir_patch_installed:
        return
    try:
        from .codegen.ir_fx import _patch_npu_inductor_ir
    except Exception:
        return
    _patch_npu_inductor_ir()
    _ir_patch_installed = True


def make_reference_key(backend: str, graph_hash: str) -> str:
    return f"{backend}:{graph_hash}"


def wants_reference_graph(ctx: Dict[str, Any]) -> bool:
    observer = get_accuracy_observer()
    if observer is None:
        return False
    wants = getattr(observer, "wants_reference_graph", None)
    return True if wants is None else bool(wants(ctx))


def register_reference(ctx: Dict[str, Any], reference: Dict[str, Any]) -> None:
    key = ctx.get("reference_key")
    if not key:
        return
    _references[key] = reference
    observer = get_accuracy_observer()
    if observer is not None:
        _call_optional(observer, "on_reference_graph", ctx, reference)


def get_reference(key: Optional[str]):
    if key is None:
        return None
    return _references.get(key)


def observe_kernel(
    ctx: Dict[str, Any],
    args,
    kwargs: Dict[str, Any],
    run_actual: Callable,
):
    observer = get_accuracy_observer()
    reference = get_reference(ctx.get("reference_key"))
    if observer is None or reference is None:
        return UNHANDLED

    run_kernel = getattr(observer, "run_kernel", None)
    if run_kernel is not None:
        return run_kernel(ctx, reference, args, kwargs, run_actual)

    state = _call_optional(
        observer, "before_kernel_run", ctx, reference, args, kwargs
    )
    result = run_actual(*args, **kwargs)
    _call_optional(
        observer, "after_kernel_run", ctx, reference, args, kwargs, result, state
    )
    return result
