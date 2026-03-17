"""
SHMEM (Shared Memory) module for PyTorch NPU.

This module provides shared memory initialization and memory management interfaces,
as well as communication domain configuration and shmem-based communication interfaces.

Key Features (Customer Value):
1. Global symmetric memory access - improves usability and programming efficiency
2. Host-side interfaces for shared memory management
3. Device-side interfaces for memory access and communication (low-latency, fine-grained)
4. Support for UBMEM, URMA and other access semantics for different communication scenarios

The underlying implementation relies on CANN's shmem management and communication capabilities.
"""

__all__ = [
    # Initialization and finalization
    "is_shmem_available",
    "initialize_shmem",
    "finalize_shmem",
    # Memory allocation
    "ShmemAllocator",
    "shmem_empty",
    # Communication domain configuration
    "enable_shmem_for_group",
    # Symmetric memory access (global shared memory)
    "get_symmetric_memory",
    "shmem_ptr",
    # Host-side management interfaces
    "get_buffer_ptrs",
    "get_rank_info",
]

from torch_npu.distributed.shmem.shmem_api import (
    is_shmem_available,
    initialize_shmem,
    finalize_shmem,
    ShmemAllocator,
    shmem_empty,
    enable_shmem_for_group,
    get_symmetric_memory,
    shmem_ptr,
    get_buffer_ptrs,
    get_rank_info,
)
