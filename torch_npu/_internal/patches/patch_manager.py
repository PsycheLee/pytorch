from collections import defaultdict
from importlib import import_module
import pkgutil
from typing import Callable, Dict, List, Optional


PatchFn = Callable[[], None]


class PatchManager:
    """
    Central patch registry for torch_npu.

    Patch files are auto-discovered from torch_npu._internal.patches.
    Files matching '*_patches.py' will be imported automatically.

    Each patch file should register patch functions through:

        @PatchManager.register_patch("group_name")
        def apply_xxx_patch():
            ...
    """

    DEFAULT_PATCH_ORDER = [
        "monkey",
        "api",
        "distributed",
        "dynamo",
        "profiler",
        "npu",
        "warning",
        "asd",
    ]

    PATCH_MODULE_SUFFIX = "_patches"

    _patch_groups: Dict[str, List[PatchFn]] = defaultdict(list)
    _custom_full_patch_order: Optional[List[str]] = None
    _builtin_patches_registered: bool = False
    _applied_groups: Dict[str, bool] = defaultdict(bool)

    @classmethod
    def register_patch(cls, group: str, fn: Optional[PatchFn] = None):
        """
        Register a patch function into a patch group.

        Supports:

            PatchManager.register_patch("graph", apply_graph_patch)

        and:

            @PatchManager.register_patch("graph")
            def apply_graph_patch():
                ...
        """
        if not isinstance(group, str) or not group:
            raise ValueError("patch group must be a non-empty string")

        def decorator(real_fn: PatchFn):
            cls._add_patch(group, real_fn)
            return real_fn

        if fn is not None:
            return decorator(fn)

        return decorator

    @classmethod
    def _add_patch(cls, group: str, fn: PatchFn):
        if fn not in cls._patch_groups[group]:
            cls._patch_groups[group].append(fn)

    @classmethod
    def set_patch_order(cls, order: List[str]):
        """
        Override full patch apply order.
        """
        cls._custom_full_patch_order = list(order)

    @classmethod
    def sorted_patch_order(cls) -> List[str]:
        """
        Resolve final patch execution order.

        - Built-in groups follow DEFAULT_PATCH_ORDER.
        - Groups not listed in DEFAULT_PATCH_ORDER are appended after default groups.
        """
        if cls._custom_full_patch_order is not None:
            base_order = list(cls._custom_full_patch_order)
        else:
            base_order = list(cls.DEFAULT_PATCH_ORDER)

        extra_groups = [
            group for group in cls._patch_groups.keys()
            if group not in base_order
        ]

        return base_order + extra_groups

    @classmethod
    def _register_builtin_patches(cls):
        """
        Auto-discover and import built-in patch modules.

        Any module under torch_npu._internal.patches whose name ends with
        '_patches' will be imported. Importing the module triggers decorators
        inside that file and registers patch functions.
        """
        if cls._builtin_patches_registered:
            return

        import torch_npu._internal.patches as patches_pkg

        prefix = patches_pkg.__name__ + "."

        for module_info in sorted(pkgutil.iter_modules(patches_pkg.__path__), key=lambda x: x.name):
            module_name = module_info.name

            if module_name == "patch_manager":
                continue
            if not module_name.endswith(cls.PATCH_MODULE_SUFFIX):
                continue

            import_module(prefix + module_name)

        cls._builtin_patches_registered = True

    @classmethod
    def apply_registered_patches(cls, group: str, *, force: bool = False):
        """
        Apply all registered patches in one group.
        """
        cls._register_builtin_patches()

        if cls._applied_groups[group] and not force:
            return

        for patch in cls._patch_groups.get(group, []):
            patch()

        cls._applied_groups[group] = True

    @classmethod
    def apply_all_registered_patches(cls, *, force: bool = False):
        """
        Apply all registered patches in resolved order.
        """
        cls._register_builtin_patches()

        for group in cls.sorted_patch_order():
            cls.apply_registered_patches(group, force=force)

    @staticmethod
    def patch_excepthook():
        """
        Patch Python global exception hook.

        Kept separate from normal patches because it is paired with shutdown
        exception handling.
        """
        from torch_npu.utils._error_code import _except_handler

        _except_handler.patch_excepthook()

    @classmethod
    def clear_for_test(cls):
        """
        Test-only helper. Do not use in normal runtime.
        """
        cls._patch_groups.clear()
        cls._custom_full_patch_order = None
        cls._builtin_patches_registered = False
        cls._applied_groups.clear()
