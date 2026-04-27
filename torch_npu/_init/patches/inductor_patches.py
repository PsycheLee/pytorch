from torch_npu._init.patches.patch_manager import PatchManager


@PatchManager.register_patch("inductor")
def apply_inductor_patch():
    from torch_npu.utils._inductor import _max_unpoolnd_patch

    _max_unpoolnd_patch()
