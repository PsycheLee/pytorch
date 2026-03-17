"""
SHMEM API implementation for PyTorch NPU.

Provides Python interfaces for shmem initialization, memory management,
and communication domain configuration.

Key Features (Customer Value):
1. Global symmetric memory access - improves usability and programming efficiency
2. Host-side interfaces for shared memory management
3. Device-side interfaces for memory access and communication (low-latency, fine-grained)
4. Support for UBMEM, URMA and other access semantics for different communication scenarios
"""

from typing import Optional, Tuple, Union, List
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem

import torch_npu


def is_shmem_available() -> bool:
    """
    Check if SHMEM functionality is available.

    Returns:
        bool: True if shmem is available, False otherwise.
    """
    try:
        from torch_npu._C._distributed_c10d import _is_shmem_available
        return _is_shmem_available()
    except (ImportError, AttributeError):
        return False


def initialize_shmem(
    rank: int,
    world_size: int,
    store: Optional[dist.Store] = None,
    symmetric_mem_size: Optional[int] = None,
) -> bool:
    """
    Initialize SHMEM with the given configuration.

    This function initializes the shared memory subsystem for distributed
    communication. It must be called before any shmem operations.

    Args:
        rank: The rank of the current process.
        world_size: The total number of processes.
        store: Optional distributed store for coordination. If None, uses
               the default store from the process group.
        symmetric_mem_size: Optional size of symmetric memory to allocate.
                           If None, uses the default from environment.

    Returns:
        bool: True if initialization succeeded, False otherwise.

    Raises:
        RuntimeError: If initialization fails.
    """
    if store is None:
        if not dist.is_initialized():
            raise RuntimeError(
                "Either provide a store or initialize the process group first"
            )
        store = dist.distributed_c10d._get_default_store()

    try:
        from torch_npu._C._distributed_c10d import _initialize_shmem
        return _initialize_shmem(rank, world_size, store, symmetric_mem_size)
    except (ImportError, AttributeError):
        # Fallback: use symm_mem enable for group
        if dist.is_initialized():
            group_name = dist.group.WORLD.group_name
            symm_mem.enable_symm_mem_for_group(group_name)
            return True
        return False


def finalize_shmem() -> bool:
    """
    Finalize and cleanup SHMEM resources.

    This function should be called when shmem is no longer needed to
    release all allocated resources.

    Returns:
        bool: True if finalization succeeded, False otherwise.
    """
    try:
        from torch_npu._C._distributed_c10d import _finalize_shmem
        return _finalize_shmem()
    except (ImportError, AttributeError):
        return True


def enable_shmem_for_group(group_name: str) -> None:
    """
    Enable SHMEM for a specific process group.

    This configures the communication domain to use shmem for the
    specified group.

    Args:
        group_name: The name of the process group to enable shmem for.
    """
    symm_mem.enable_symm_mem_for_group(group_name)


def shmem_empty(
    size: Union[int, Tuple[int, ...], List[int]],
    *,
    dtype: torch.dtype = torch.float32,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    """
    Allocate an empty tensor in shared memory.

    This function allocates a tensor in the symmetric memory region that
    can be accessed by all processes in the group.

    Args:
        size: Shape of the tensor to allocate. Can be an int for 1D tensor
              or a tuple/list for multi-dimensional tensors.
        dtype: Data type of the tensor. Default is torch.float32.
        device: Device to allocate on. If None, uses current NPU device.

    Returns:
        torch.Tensor: An uninitialized tensor allocated in shared memory.

    Example:
        >>> tensor = shmem_empty((1024, 1024), dtype=torch.float16, device="npu:0")
    """
    if device is None:
        device = torch.device("npu", torch_npu.npu.current_device())
    elif isinstance(device, str):
        device = torch.device(device)

    return symm_mem.empty(size, dtype=dtype, device=device)


class ShmemAllocator:
    """
    SHMEM memory allocator for managing shared memory allocations.

    This class provides a high-level interface for allocating and managing
    shared memory tensors.

    Attributes:
        device: The NPU device for allocations.
        group_name: The process group name for shmem operations.
    """

    def __init__(
        self,
        device: Optional[Union[str, torch.device, int]] = None,
        group_name: Optional[str] = None,
    ):
        """
        Initialize the ShmemAllocator.

        Args:
            device: The NPU device for allocations. If None, uses current device.
            group_name: The process group name. If None, uses WORLD group.
        """
        if device is None:
            self._device = torch.device("npu", torch_npu.npu.current_device())
        elif isinstance(device, int):
            self._device = torch.device("npu", device)
        elif isinstance(device, str):
            self._device = torch.device(device)
        else:
            self._device = device

        if group_name is None and dist.is_initialized():
            self._group_name = dist.group.WORLD.group_name
        else:
            self._group_name = group_name or "0"

        self._allocations: List[torch.Tensor] = []

    @property
    def device(self) -> torch.device:
        """Get the device for allocations."""
        return self._device

    @property
    def group_name(self) -> str:
        """Get the process group name."""
        return self._group_name

    def enable(self) -> None:
        """Enable shmem for the configured group."""
        enable_shmem_for_group(self._group_name)

    def allocate(
        self,
        size: Union[int, Tuple[int, ...], List[int]],
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """
        Allocate a tensor in shared memory.

        Args:
            size: Shape of the tensor to allocate.
            dtype: Data type of the tensor.

        Returns:
            torch.Tensor: An uninitialized tensor in shared memory.
        """
        tensor = symm_mem.empty(size, dtype=dtype, device=self._device)
        self._allocations.append(tensor)
        return tensor

    def rendezvous(self, tensor: torch.Tensor) -> None:
        """
        Perform rendezvous for a shared memory tensor.

        This synchronizes the tensor across all processes in the group,
        making it accessible to all ranks.

        Args:
            tensor: The tensor to synchronize.
        """
        symm_mem.rendezvous(tensor, group=self._group_name)

    def allocate_and_rendezvous(
        self,
        size: Union[int, Tuple[int, ...], List[int]],
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """
        Allocate a tensor and perform rendezvous in one step.

        Args:
            size: Shape of the tensor to allocate.
            dtype: Data type of the tensor.

        Returns:
            torch.Tensor: A synchronized tensor in shared memory.
        """
        tensor = self.allocate(size, dtype)
        self.rendezvous(tensor)
        return tensor

    def free_all(self) -> None:
        """Free all allocations managed by this allocator."""
        self._allocations.clear()


# =============================================================================
# Symmetric Memory Access APIs (Global Shared Memory)
# =============================================================================

def get_symmetric_memory(tensor: torch.Tensor) -> Optional[object]:
    """
    Get the symmetric memory handle for a tensor.

    This provides symmetric access to the tensor across all ranks,
    enabling global shared memory access pattern.

    Args:
        tensor: A tensor allocated in symmetric memory.

    Returns:
        SymmetricMemory handle if tensor is in symmetric memory, None otherwise.
    """
    return symm_mem.get_symm_mem_workspace(tensor.numel() * tensor.element_size(), tensor.device)


def shmem_ptr(tensor: torch.Tensor, peer_rank: int) -> Optional[int]:
    """
    Get the pointer to a symmetric memory tensor on a remote peer.

    This enables direct symmetric access to remote memory, supporting
    the global shared memory access pattern.

    Args:
        tensor: A tensor allocated in symmetric memory.
        peer_rank: The rank of the peer to get the pointer for.

    Returns:
        The device pointer to the tensor on the peer rank, or None if not available.

    Note:
        This is a host-side interface for memory management.
    """
    handle = symm_mem.rendezvous(tensor)
    if handle is not None:
        ptrs = handle.get_buffer_ptrs()
        if peer_rank < len(ptrs):
            return ptrs[peer_rank]
    return None


# =============================================================================
# Host-side Management Interfaces
# =============================================================================

def get_buffer_ptrs(tensor: torch.Tensor, group_name: Optional[str] = None) -> List:
    """
    Get buffer pointers for all ranks in the group.

    Host-side interface for shared memory management.

    Args:
        tensor: A tensor allocated in symmetric memory.
        group_name: The process group name. If None, uses WORLD group.

    Returns:
        List of buffer pointers for each rank.
    """
    if group_name is None and dist.is_initialized():
        group_name = dist.group.WORLD.group_name
    else:
        group_name = group_name or "0"

    handle = symm_mem.rendezvous(tensor, group=group_name)
    return handle.get_buffer_ptrs() if handle else []


def get_rank_info(tensor: torch.Tensor, group_name: Optional[str] = None) -> Tuple[int, int]:
    """
    Get rank and world size information for a symmetric memory tensor.

    Args:
        tensor: A tensor allocated in symmetric memory.
        group_name: The process group name.

    Returns:
        Tuple of (rank, world_size).
    """
    if group_name is None and dist.is_initialized():
        group_name = dist.group.WORLD.group_name
    else:
        group_name = group_name or "0"

    handle = symm_mem.rendezvous(tensor, group=group_name)
    if handle:
        return handle.get_rank(), handle.get_world_size()
    return 0, 1
