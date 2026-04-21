__all__ = ["apply_all_patches"]
_PATCHES_APPLIED = False


def apply_all_patches(force: bool = False):
    global _PATCHES_APPLIED

    if _PATCHES_APPLIED and not force:
        return

    from .monkey_patches import apply_monkey_patches
    from .class_patches import apply_class_patches

    apply_monkey_patches()
    apply_class_patches()
    _PATCHES_APPLIED = True
