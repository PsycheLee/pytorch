from .patch_manager import apply_all_patches
from .dynamo_patches import apply_dynamo_post_init_patches

__all__ = [
    "apply_all_patches",
    "apply_dynamo_post_init_patches",
]
