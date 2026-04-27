# Internal patch management package for torch_npu.
# Keep this package initializer side-effect free.
#
# Patch modules are auto-discovered by PatchManager. Do not import concrete
# *_patches modules here.

from torch_npu._internal.patches.patch_manager import PatchManager

__all__ = ["PatchManager"]
