"""NPU scheduling - extends TritonScheduling with NPU-specific kernel."""

import logging

from torch._inductor.codegen.common import BackendFeature
from torch._inductor.codegen.triton import TritonScheduling, TritonKernel

from .triton import NPUTritonKernel

logger = logging.getLogger(__name__)


class NPUScheduling(TritonScheduling):
    """
    NPU scheduling that extends TritonScheduling.

    Most scheduling logic is delegated to TritonScheduling.
    Only kernel type is overridden to use NPUTritonKernel.
    """

    kernel_type: type[TritonKernel] = NPUTritonKernel

    def __init__(self, scheduler):
        super().__init__(scheduler)
        logger.debug("NPU new backend: NPUScheduling initialized")

    @classmethod
    def get_backend_features(cls, device):
        # NPU does not support all backend features.
        # Disable SORT and SCAN to avoid BiShengIR compiler crashes on
        # fused sort/cumsum/cumprod patterns that crash with 9D tensors
        # or type mismatches.
        features = super().get_backend_features(device) if hasattr(super(), 'get_backend_features') else set()
        features -= {BackendFeature.SORT, BackendFeature.SCAN}
        return features
