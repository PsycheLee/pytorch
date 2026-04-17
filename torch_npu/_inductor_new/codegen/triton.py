"""NPU-specific Triton kernel codegen."""

import torch

from torch._inductor.codegen.triton import TritonKernel


class NPUTritonKernel(TritonKernel):
    """
    NPU-specific Triton kernel.

    Extends TritonKernel for NPU-specific behavior:
    - Memory alignment (32-byte for NPU)
    - NPU-specific kernel launch configuration
    """

    def get_aligned_numel(self, dtype):
        """
        NPU requires 32-byte alignment for memory access.

        Args:
            dtype: PyTorch dtype

        Returns:
            Number of elements to align to 32 bytes
        """
        byte_per_numel = {
            torch.float32: 4,
            torch.float64: 8,
            torch.float16: 2,
            torch.bfloat16: 2,
            torch.int32: 4,
            torch.int64: 8,
            torch.int16: 2,
            torch.int8: 1,
            torch.bool: 1,
        }
        bytes_per_elem = byte_per_numel.get(dtype, 4)
        return 32 // bytes_per_elem
