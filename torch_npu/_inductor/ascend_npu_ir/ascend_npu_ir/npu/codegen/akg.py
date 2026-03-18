from itertools import count
from typing import Any, Dict, List, Optional, Tuple
import os
import sys
import importlib
from pathlib import Path
import re
import tempfile
import getpass
import sympy
import torch
import torch_npu
from torch._inductor import config, metrics
from torch._inductor.codegen.common import IndentedBuffer
from torch._inductor.codegen.simd import code_hash
from torch._inductor.codegen.triton import (
    FixedTritonConfig,
    TritonKernel,
    TritonScheduling,
)
from torch._inductor.codecache import get_path
from torch._inductor.scheduler import Scheduler
from torch._inductor.utils import (
    get_fused_kernel_name,
)
from torch._inductor.virtualized import V
from torch_mlir.compiler_utils import OutputType

from ... import config as anir_config
from ...npu.utils import (
    is_fx_dynamic,
    logger,
    modify_gm_for_acc_comp,
    npu_cast_to_prim_cast,
    scalarize_tensor_ops_on_scalars,
    get_num_call_functions,
    to_folder,
)
from ...npu.codegen.meta_kernel import NpuMetaKernel, NpuMetaScheduling, create_fx_from_snodes_by_traced_graph


id_iter = count()


class AkgKernel(NpuMetaKernel):

    def get_mlir_output_type(self):
        return OutputType.RAW

    def call_kernel(self, name: str, node=None):
        wrapper = V.graph.wrapper_code
        call_args = self.get_call_args()
        
        if len(call_args) > 0:
            wrapper.generate_kernel_call(
                name,
                call_args,
            )


class AkgScheduling(NpuMetaScheduling):
    meta_kernel_type = AkgKernel

    def __init__(self, sched: Scheduler):
        super().__init__(sched)

    def _get_compile_api(self) -> str:
        return "akg_auto_fallback"
