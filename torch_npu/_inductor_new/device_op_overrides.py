"""NPU-specific device operation overrides for inductor codegen."""

from typing import Optional

from torch._inductor.codegen.common import DeviceOpOverrides


class NPUDeviceOpOverrides(DeviceOpOverrides):
    """Device operation overrides for NPU backend."""

    def import_get_raw_stream_as(self, name: str) -> str:
        """Import statement for getting raw stream."""
        return f"from torch_npu._C import _npu_getCurrentRawStream as {name}"

    def set_device(self, device_idx: int) -> str:
        """Set the current NPU device."""
        return f"torch.npu.set_device({device_idx})"

    def synchronize(self) -> str:
        """Synchronize NPU device."""
        return "torch.npu.synchronize()"

    def device_guard(self, device_idx: int) -> str:
        """Context manager for device setting using the standard DeviceGuard."""
        # Use the standard DeviceGuard from torch._dynamo.device_interface
        # which works with the NpuInterface registered in torch_npu
        return f"torch._dynamo.device_interface.DeviceGuard(torch._dynamo.device_interface.get_interface_for_device('npu'), {device_idx})"

    def cpp_device_guard(self) -> str:
        """C++ device guard class."""
        return "at::DeviceGuard"

    def cpp_aoti_device_guard(self) -> str:
        """AOTI C++ device guard."""
        return "AOTINpuGuard"

    def cpp_stream_guard(self) -> str:
        """C++ stream guard class."""
        return "at::StreamGuard"

    def cpp_aoti_stream_guard(self) -> str:
        """AOTI C++ stream guard."""
        return "AOTINpuStreamGuard"

    def cpp_getStreamFromExternal(self) -> str:
        """C++ function to get stream from external."""
        return "at::getStreamFromExternal"

    def kernel_header(self) -> str:
        """Additional headers for NPU kernels."""
        return ""

    def kernel_driver(self) -> str:
        """Additional driver code for NPU kernels."""
        return ""

    def cpp_stream_type(self) -> str:
        """C++ stream type."""
        return "c10::Stream*"

    def aoti_get_stream(self) -> str:
        """AOTI function to get stream."""
        return "aoti_torch_get_current_npu_stream"

    def cpp_kernel_type(self) -> str:
        """C++ kernel type."""
        return "void*"

    def cpp_device_ptr(self) -> str:
        """C++ device pointer type."""
        return "void *"

    def tma_descriptor_helpers(self) -> str:
        """TMA descriptor helpers (not used for NPU)."""
        return ""

    def cpp_global_scratch(self, idx: int) -> Optional[tuple[str, str]]:
        """Global scratch space for NPU."""
        return None
