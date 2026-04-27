from torch_npu._internal.patches.patch_manager import PatchManager


@PatchManager.register_patch("asd")
def apply_asd_patch():
    import torch_npu.asd as asd

    asd.apply_asd_patch()
