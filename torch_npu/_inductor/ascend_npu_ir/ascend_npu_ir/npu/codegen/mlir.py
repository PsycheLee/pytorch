from typing import Optional

from torch._inductor.scheduler import Scheduler

from ...npu.codegen.meta_kernel import NpuMetaKernel, NpuMetaScheduling


class NpuMlirKernel(NpuMetaKernel):
    def build_gm_with_prim_cast(self, gm):
        from ...npu.utils import npu_cast_to_prim_cast

        return npu_cast_to_prim_cast(gm)

    def get_mlir_output_type(self):
        return None


class NpuMlirScheduling(NpuMetaScheduling):
    meta_kernel_type = NpuMlirKernel

    def __init__(self, scheduler: Scheduler):
        super().__init__(scheduler)
