"""NPU-specific C++ wrapper that extends CppWrapperGpu for Triton kernel support."""

from torch._inductor.codegen.common import get_device_op_overrides
from torch._inductor.codegen.cpp_wrapper_gpu import CppWrapperGpu


class CppWrapperNpu(CppWrapperGpu):
    """
    C++ wrapper for NPU that extends CppWrapperGpu.

    CppWrapperCpu is designed for CPU C++ kernels only (expects string arg_types).
    CppWrapperGpu properly handles Triton kernels by delegating to PythonWrapperCodegen.
    NPU uses Triton kernels, so we extend CppWrapperGpu with device="npu".
    """

    def __init__(self):
        self.device = "npu"
        self.device_codegen = get_device_op_overrides(self.device)
        super().__init__()
