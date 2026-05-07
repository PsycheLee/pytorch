import functools
from collections.abc import Callable


FilterFn = Callable[[list], list[bool]]

_DICT_GUARD_TYPES = frozenset(
    {
        "DICT_VERSION",
        "DICT_KEYS",
        "DICT_KEYS_MATCH",
        "DICT_CONTAINS",
    }
)

_OPTIONAL_TYPE_GUARD_TYPES = frozenset(
    {
        "TYPE_MATCH",
        "OPTIONAL_TENSOR",
    }
)

_HASATTR_GUARD_TYPES = frozenset(
    {
        "HASATTR",
        "NOT_PRESENT_IN_GENERIC_DICT",
    }
)

_RUNTIME_STATE_GUARD_TYPES = frozenset(
    {
        "GRAD_MODE",
        "TORCH_FUNCTION_STATE",
        "GLOBAL_STATE",
        "DEFAULT_DEVICE",
        "DETERMINISTIC_ALGORITHMS",
        "AUTOCAST_STATE",
        "FSDP_TRAINING_STATE",
    }
)

_ORIGINAL_TORCH_COMPILE = None
_TORCH_COMPILE_STACK = []


def _entry_type(entry) -> str:
    return getattr(entry, "guard_type", "") or ""


def make_npu_guard_filter(
    *,
    disable_dict_version: bool = False,
    disable_optional_type: bool = False,
    disable_hasattr: bool = False,
    disable_runtime_state: bool = False,
) -> FilterFn:
    def _filter(entries) -> list[bool]:
        keep = [True] * len(entries)
        for i, e in enumerate(entries):
            t = _entry_type(e)
            if disable_dict_version and t in _DICT_GUARD_TYPES:
                keep[i] = False
                continue
            if disable_optional_type and t in _OPTIONAL_TYPE_GUARD_TYPES:
                keep[i] = False
                continue
            if disable_hasattr and t in _HASATTR_GUARD_TYPES:
                keep[i] = False
                continue
            if disable_runtime_state and t in _RUNTIME_STATE_GUARD_TYPES:
                keep[i] = False
                continue
        return keep

    return _filter


def _supports_dynamo_guard_filter_config() -> bool:
    import torch._dynamo.config as cfg

    return hasattr(cfg, "_config") and "guard_filter_fn" in cfg._config


def _set_wrapped_torch_compile(filter_fn: FilterFn | None) -> None:
    import torch

    global _ORIGINAL_TORCH_COMPILE
    if _ORIGINAL_TORCH_COMPILE is None:
        _ORIGINAL_TORCH_COMPILE = torch.compile

    if filter_fn is None:
        torch.compile = _ORIGINAL_TORCH_COMPILE
        return

    @functools.wraps(_ORIGINAL_TORCH_COMPILE)
    def wrapped_compile(model=None, *args, **kwargs):
        options = kwargs.get("options")
        if options is None:
            options = {}
        else:
            options = dict(options)
        options.setdefault("guard_filter_fn", filter_fn)
        kwargs["options"] = options
        return _ORIGINAL_TORCH_COMPILE(model, *args, **kwargs)

    torch.compile = wrapped_compile


def _install_global_guard_filter(filter_fn: FilterFn):
    if _supports_dynamo_guard_filter_config():
        import torch._dynamo.config as cfg

        prev = getattr(cfg, "guard_filter_fn", None)
        cfg.guard_filter_fn = filter_fn
        return ("dynamo_config", prev)

    previous = _TORCH_COMPILE_STACK[-1] if _TORCH_COMPILE_STACK else None
    _TORCH_COMPILE_STACK.append(filter_fn)
    _set_wrapped_torch_compile(filter_fn)
    return ("torch_compile", previous)


def _restore_global_guard_filter(state) -> None:
    kind, prev = state
    if kind == "dynamo_config":
        import torch._dynamo.config as cfg

        cfg.guard_filter_fn = prev
        return

    if _TORCH_COMPILE_STACK:
        _TORCH_COMPILE_STACK.pop()
    if _TORCH_COMPILE_STACK:
        _set_wrapped_torch_compile(_TORCH_COMPILE_STACK[-1])
    else:
        _set_wrapped_torch_compile(None)


def _get_installed_guard_filter():
    if _supports_dynamo_guard_filter_config():
        import torch._dynamo.config as cfg

        return getattr(cfg, "guard_filter_fn", None)

    import torch

    compile_fn = torch.compile
    closure = getattr(compile_fn, "__closure__", None) or ()
    for cell in closure:
        try:
            value = cell.cell_contents
        except ValueError:
            continue
        if callable(value) and getattr(value, "__name__", "") == "_filter":
            return value
    return None


def _set_installed_guard_filter(filter_fn) -> None:
    if _supports_dynamo_guard_filter_config():
        import torch._dynamo.config as cfg

        cfg.guard_filter_fn = filter_fn
        return

    if filter_fn is None:
        _set_wrapped_torch_compile(None)
        _TORCH_COMPILE_STACK.clear()
        return

    _TORCH_COMPILE_STACK.clear()
    _TORCH_COMPILE_STACK.append(filter_fn)
    _set_wrapped_torch_compile(filter_fn)


class NpuGuardPolicy:
    def __init__(
        self,
        *,
        filter_fn: FilterFn | None = None,
        disable_dict_version: bool = False,
        disable_optional_type: bool = False,
        disable_hasattr: bool = False,
        disable_runtime_state: bool = False,
    ):
        switches_used = any(
            [
                disable_dict_version,
                disable_optional_type,
                disable_hasattr,
                disable_runtime_state,
            ]
        )
        if filter_fn is not None and switches_used:
            raise ValueError("filter_fn and disable_* switches are mutually exclusive")

        if filter_fn is not None:
            self._fn = filter_fn
        else:
            self._fn = make_npu_guard_filter(
                disable_dict_version=disable_dict_version,
                disable_optional_type=disable_optional_type,
                disable_hasattr=disable_hasattr,
                disable_runtime_state=disable_runtime_state,
            )
        self._prev = None
        self._active = False

    def __enter__(self) -> "NpuGuardPolicy":
        self._prev = _install_global_guard_filter(self._fn)
        self._active = True
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if not self._active:
            return
        _restore_global_guard_filter(self._prev)
        self._prev = None
        self._active = False


__all__ = [
    "make_npu_guard_filter",
    "NpuGuardPolicy",
]
