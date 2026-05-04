"""NPU scheduling - extends TritonScheduling with NPU-specific kernel."""

import logging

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
