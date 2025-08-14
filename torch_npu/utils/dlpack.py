import enum
import torch

from torch_npu._C import _npu_from_dlpack
from torch_npu._C import _npu_to_dlpack


def _to_dlpack(tensor):
    r"""to_dlpack(tensor) -> PyCapsule

    Returns an opaque object (a "DLPack capsule") representing the tensor.

    .. note::
      ``to_dlpack`` is a legacy DLPack interface. The capsule it returns
      cannot be used for anything in Python other than use it as input to
      ``from_dlpack``. The more idiomatic use of DLPack is to call
      ``from_dlpack`` directly on the tensor object - this works when that
      object has a ``__dlpack__`` method, which PyTorch and most other
      libraries indeed have now.

    .. warning::
      Only call ``from_dlpack`` once per capsule produced with ``to_dlpack``.
      Behavior when a capsule is consumed multiple times is undefined.

    Args:
        tensor: a tensor to be exported

    The DLPack capsule shares the tensor's memory.
    """
    return _npu_to_dlpack(tensor)


def _from_dlpack(ext_tensor) -> 'torch.Tensor':
    """from_dlpack(ext_tensor) -> Tensor

    Converts a tensor from an external library into a ``torch.Tensor``.

    The returned PyTorch tensor will share the memory with the input tensor
    (which may have come from another library). Note that in-place operations
    will therefore also affect the data of the input tensor. This may lead to
    unexpected issues (e.g., other libraries may have read-only flags or
    immutable data structures), so the user should only do this if they know
    for sure that this is fine.

    Args:
        ext_tensor (object with ``__dlpack__`` attribute, or a DLPack capsule):
            The tensor or DLPack capsule to convert.

            If ``ext_tensor`` is a tensor (or ndarray) object, it must support
            the ``__dlpack__`` protocol (i.e., have a ``ext_tensor.__dlpack__``
            method). Otherwise ``ext_tensor`` may be a DLPack capsule, which is
            an opaque ``PyCapsule`` instance, typically produced by a
            ``to_dlpack`` function or method.

    Examples::

        >>> import torch.utils.dlpack
        >>> t = torch.arange(4)

        # Convert a tensor directly (supported in PyTorch >= 1.10)
        >>> t2 = torch.from_dlpack(t)
        >>> t2[:2] = -1  # show that memory is shared
        >>> t2
        tensor([-1, -1,  2,  3])
        >>> t
        tensor([-1, -1,  2,  3])

        # The old-style DLPack usage, with an intermediate capsule object
        >>> capsule = torch.utils.dlpack.to_dlpack(t)
        >>> capsule
        <capsule object "dltensor" at ...>
        >>> t3 = torch.from_dlpack(capsule)
        >>> t3
        tensor([-1, -1,  2,  3])
        >>> t3[0] = -9  # now we're sharing memory between 3 tensors
        >>> t3
        tensor([-9, -1,  2,  3])
        >>> t2
        tensor([-9, -1,  2,  3])
        >>> t
        tensor([-9, -1,  2,  3])

    """
    if hasattr(ext_tensor, '__dlpack__'):
        dlpack = ext_tensor.__dlpack__()
    else:
        # Patch mechanism to make torch.utils.dlpack calls use torch_npu implementation
def _apply_dlpack_patch():
    """Patch torch.utils.dlpack and torch.utils to use torch_npu implementation for NPU tensors"""
    import torch.utils.dlpack as torch_dlpack
    
    # Store original functions
    _original_to_dlpack = torch_dlpack.to_dlpack
    _original_from_dlpack = torch_dlpack.from_dlpack
    
    def create_patched_to_dlpack(module_name):
        """Create a patched to_dlpack function with proper __module__ attribute"""
        def patched_to_dlpack(tensor):
            """Patched to_dlpack that uses torch_npu implementation for NPU tensors"""
            if hasattr(tensor, 'device') and tensor.device.type == 'npu':
                return _to_dlpack(tensor)
            return _original_to_dlpack(tensor)
        patched_to_dlpack.__module__ = module_name
        return patched_to_dlpack
    
    def create_patched_from_dlpack(module_name):
        """Create a patched from_dlpack function with proper __module__ attribute"""
        def patched_from_dlpack(ext_tensor):
            """Patched from_dlpack that uses torch_npu implementation when appropriate"""
            # For NPU tensors or when torch_npu is available, use our implementation
            try:
                return _from_dlpack(ext_tensor)
            except Exception:
                # Fallback to original implementation
                return _original_from_dlpack(ext_tensor)
        patched_from_dlpack.__module__ = module_name
        return patched_from_dlpack
    
    # Apply patches to torch.utils.dlpack
    torch_dlpack.to_dlpack = create_patched_to_dlpack('torch.utils.dlpack')
    torch_dlpack.from_dlpack = create_patched_from_dlpack('torch.utils.dlpack')
    
    # Also patch torch.utils.to_dlpack and torch.utils.from_dlpack if they exist
    if hasattr(torch.utils, 'to_dlpack'):
        _original_torch_utils_to_dlpack = torch.utils.to_dlpack
        torch.utils.to_dlpack = create_patched_to_dlpack('torch.utils')
    
    if hasattr(torch.utils, 'from_dlpack'):
        _original_torch_utils_from_dlpack = torch.utils.from_dlpack
        torch.utils.from_dlpack = create_patched_from_dlpack('torch.utils')
    
    # Also patch torch.from_dlpack and torch.to_dlpack if they exist
    if hasattr(torch, 'from_dlpack'):
        _original_torch_from_dlpack = torch.from_dlpack
        torch.from_dlpack = create_patched_from_dlpack('torch')
        
    if hasattr(torch, 'to_dlpack'):
        _original_torch_to_dlpack = torch.to_dlpack
        torch.to_dlpack = create_patched_to_dlpack('torch')
        
        # Add to_dlpack to torch.__all__ if it exists, otherwise create it
        if not hasattr(torch, '__all__'):
            torch.__all__ = []
        if 'to_dlpack' not in torch.__all__:
            torch.__all__.append('to_dlpack')
    
    # Also ensure from_dlpack is in torch.__all__ if it exists
    if hasattr(torch, 'from_dlpack'):
        if not hasattr(torch, '__all__'):
            torch.__all__ = []
        if 'from_dlpack' not in torch.__all__:
            torch.__all__.append('from_dlpack')
