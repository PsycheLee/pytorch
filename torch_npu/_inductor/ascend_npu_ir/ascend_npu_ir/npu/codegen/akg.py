from itertools import count
from typing import Dict, List, Optional

import os
import re
import tempfile
import getpass
import sympy
import torch
import torch_mlir
import sys
import importlib
from pathlib import Path
from torch._functorch.aot_autograd import (
    get_aot_compilation_context,
    set_model_name,
)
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
    get_kernel_metadata,
)
from torch._inductor.virtualized import V
from torch_mlir.compiler_utils import OutputType
from torch._functorch.aot_autograd import (
    set_model_name,
    get_aot_compilation_context,
)
from torch_mlir.compiler_utils import OutputType
from ... import config as anir_config
from ...npu.utils import (
    is_fx_dynamic,
    logger,
    modify_gm_for_acc_comp,
    npu_cast_to_prim_cast,
    scalarize_tensor_ops_on_scalars,
    get_num_call_functions,
    to_folder
)
from torch._dynamo.device_interface import get_interface_for_device
from ..torch_mlir_patch import stateless_fx_import
from ...npu.codegen.mlir import (
    create_fx_from_snodes_by_traced_graph,
    NpuMlirScheduling,
    NpuMlirKernel,
    NpuTritonKernel,
)
from torch._inductor.codegen.simd import SIMDKernelFeatures, MultiKernel

try:
    from akg.kernel import Kernel as MlirKernel
    print("ok")
except ImportError:
    logger.warning("akg is not installed, install it first.")

id_iter = count()

FORCE_FALLBACK_KERNELS = {}

def default_cache_dir() -> str:
    sanitized_username = re.sub(r'[\\/:*?"<>|]', "_", getpass.getuser())
    return os.path.join(tempfile.gettempdir(), "torchinductor_" + sanitized_username)

def ensure_cache_dir() -> str:
    cache_dir = os.environ.get("TORCHINDUCTOR_CACHE_DIR")
    if cache_dir is None:
        cache_dir = default_cache_dir()
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache_dir
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    return cache_dir

class AkgCompiler:
    def __init__(self, kernel_meta=None):
        self.kernel_name = kernel_meta.get('kernel_name')
        self.kernel_meta = kernel_meta
        self.kernel = MlirKernel(kernel_meta)
        self.compile_success = False
        self.fallback_call = None

    def force_fallback(self, kernel_name: str) -> bool:
        "判断该 kernel 是否在强制 fallback 名单中"
        k = self.kernel_name
        if not k:
            return False
        ff = FORCE_FALLBACK_KERNELS
        return k in ff

    def compile(self, input_mlir):
        # 强制 fallback 单算子
        if self.force_fallback(self.kernel_name):
            self.compile_success = False
            self.fallback_call = self._build_fx_fallback()
            logger.warning(
                f"AKG compile skipped for {self.kernel_name}, "
                f"forced fallback to FX by whitelist/blacklist."
            )
            return

        try:
            self.kernel.compile(input_mlir)
            self.compile_success = True
        except Exception as e:
            self.compile_success = False

            # 构造 fallback callable
            self.fallback_call = self._build_fx_fallback()

            logger.warning(
                f"AKG compile failed for {self.kernel_name}, "
                f"fallback to FX. reason: {e}"
            )
        
    def run(self, *args, **kwargs):
        if self.compile_success:
            return self.kernel.run(*args, **kwargs)
        else:
            if self.fallback_call is None:
                raise RuntimeError("No valid fallback callable.")
            return self.fallback_call(*args, **kwargs)

    def _build_fx_fallback(self):
        cache_dir = ensure_cache_dir()
        num_outputs = self.kernel_meta.get('num_outputs', 0)

        def fx_graph_call(module: torch.nn.Module, num_outputs):
            def module_call(*args, **kwargs):
                actual_args = args[:-num_outputs]
                actual_outputs = module.forward(*actual_args)
                for out1, out2 in zip(actual_outputs, args[-num_outputs:]):
                    out2.data = out1.data
            return module_call

        traced_graph_hash = self.kernel_meta.get('traced_graph_hash')
        traced_graph_cache = os.path.join(
            cache_dir,
            self.kernel_meta.get('traced_graph_cache') or "traced_graph_cache"
        )

        device_index = self.kernel_meta.get('device_index')
        dump_path = os.path.join(
            traced_graph_cache, str(device_index), traced_graph_hash
        )

        sys.path.append(dump_path)
        module = importlib.import_module(traced_graph_hash)
        sys.path.remove(dump_path)

        Model = getattr(module, traced_graph_hash)
        if Model is None:
            raise RuntimeError('Cannot find valid graph module!')

        model = Model()
        return fx_graph_call(model, num_outputs)

class AkgKernel(NpuMlirKernel):
    def codegen_kernel(self, name=None):
        code = IndentedBuffer()


        scalarize_tensor_ops_on_scalars(self._gm_with_prim_cast)
        set_model_name(f'MODEL_NAME')
        *_, model_name, nth_graph = get_aot_compilation_context()

        mlir_module = stateless_fx_import(
            self._gm_with_prim_cast, 
            model_name=model_name,
            output_type=OutputType.LINALG_ON_TENSORS,
            import_symbolic_shape_expressions=False)

        code.splice(f'{str(mlir_module)}')

        return code.getvalue()


class AkgScheduling(NpuMlirScheduling):
    kernel_type = AkgKernel

    def __init__(self, sched: Scheduler):
        super().__init__(sched)

    def codegen_node_schedule(self, kernel_features: SIMDKernelFeatures, nodes):
        """与 MLIR 后端保持一致的 FX 图生成流程：先执行预处理填充 removed_buffers/inplaced_to_remove，再 create_fx。"""
        node_schedule = kernel_features.node_schedule

        # 与 MLIR 相同：使用 NpuTritonKernel 执行预处理（select_tiling -> codegen_node_schedule_with_kernel）
        # 以正确填充 V.graph.removed_buffers / inplaced_to_remove，否则 create_fx 会生成不同的 call_outputs/outputs
        tiling = self.select_tiling(
            node_schedule, kernel_features.numel, kernel_features.reduction_numel
        )
        _orig_kernel_type = self.kernel_type
        self.kernel_type = NpuTritonKernel
        try:
            kernels = self.create_kernel_choices(
                kernel_features, [tiling], {"features": kernel_features}
            )
            for kernel in kernels:
                self.codegen_node_schedule_with_kernel(node_schedule, kernel)
            MultiKernel.merge_workspaces_inplace(kernels)
            for kernel in kernels:
                V.graph.removed_buffers |= kernel.removed_buffers
                V.graph.inplaced_to_remove |= kernel.inplaced_to_remove
            if not anir_config.traced_graph_cache:
                anir_config.traced_graph_cache = "traced_graph_cache"
            os.makedirs(
                os.path.join(os.getenv("TORCHINDUCTOR_CACHE_DIR", ""), anir_config.traced_graph_cache),
                exist_ok=True,
            )
            traced_graph, call_args, compile_kwargs = create_fx_from_snodes_by_traced_graph(nodes, kernels[0])
        finally:
            self.kernel_type = _orig_kernel_type

        akg_kernel = AkgKernel(traced_graph, nodes, call_args, **compile_kwargs)
        with V.set_kernel_handler(akg_kernel):
            src_code = akg_kernel.codegen_kernel()

        kernel_name = self.define_kernel(src_code, akg_kernel, traced_graph)

        for node in kernel_features.scheduler_nodes():
            node.mark_run()

        self.codegen_comment(node_schedule)
        akg_kernel.call_kernel(kernel_name, None)

        self.scheduler.free_buffers()

    def define_kernel(self, src_code, mlir_kernel, traced_graph, mode=None):
        print(f"[AKG] define_kernel: 开始定义 kernel, mode={mode}", flush=True)

        if mode is None:
            mode = anir_config._get_compile_mode()
        wrapper = V.graph.wrapper_code
        kernel_key = (src_code, tuple(mlir_kernel.non_contiguous_indices))
        
        if kernel_key in wrapper.src_to_kernel:
            kernel_name = wrapper.src_to_kernel[kernel_key]
        else:
            print(f"[AKG] define_kernel: 创建新的 kernel", flush=True)
            fused_name = (
                get_fused_kernel_name(mlir_kernel._snodes, config.triton.descriptive_names)
                if config.triton.descriptive_names
                else ""
            )

            if mode in ["complete_fallback", "auto_fallback"]:
                fx_graph_suffix = f"{next(id_iter)}"
                kernel_name = "_".join(["akg", fused_name, fx_graph_suffix, "auto_fallback"])
            else:
                kernel_suffix = wrapper.next_kernel_suffix()
                kernel_name = "_".join(["akg", fused_name, kernel_suffix])
            


            is_dynamic = mlir_kernel._is_dynamic
            current_device = V.graph.get_current_device_or_throw()
            # 获取设备型号信息（如 Ascend910B）
            device_interface = get_interface_for_device(current_device.type)
            device = torch.device(current_device.type, current_device.index)
            device_name = device_interface.get_compute_capability(device)  # 返回设备名称，如 "Ascend910B"
            print("打印设备信息：")
            print("device_str:", current_device.type)
            print("device_index:", current_device.index)
            print("device_name:", device_name)
            
            traced_graph_hash = code_hash(
                traced_graph.print_readable(print_output=False) + kernel_name
            )

            num_call_functions = get_num_call_functions(mlir_kernel._gm)

            if num_call_functions <= 1 or kernel_name in anir_config.force_fallback_kernel_names:
                mode = "complete_fallback"
                print(f"[AKG] define_kernel: 强制切换到 complete_fallback 模式, num_call_functions={num_call_functions}, kernel_name={kernel_name}", flush=True)
            
            print(f"[AKG] define_kernel: kernel_name={kernel_name}, traced_graph_hash={traced_graph_hash}, is_dynamic={is_dynamic}, num_outputs={mlir_kernel.num_outputs}, mode={mode}", flush=True)

            kernel_meta = {
                'device_str': current_device.type,
                'device_index': current_device.index,
                'device_name': device_name,
                'kernel_name': kernel_name,
                'num_outputs': mlir_kernel.num_outputs,
                'non_contiguous_indices': mlir_kernel.non_contiguous_indices,
                'dynamic': is_dynamic,
                'mutated_indices': mlir_kernel.mutated_indices,
                'traced_graph_cache': anir_config.traced_graph_cache or "traced_graph_cache",
                'traced_graph_hash': traced_graph_hash,
                'num_call_functions': get_num_call_functions(mlir_kernel._gm),
            }

            print(f"[AKG] define_kernel: kernel_meta prepared - device={kernel_meta['device_str']}:{kernel_meta['device_index']}, traced_graph_cache={kernel_meta['traced_graph_cache']}", flush=True)

            wrapper.src_to_kernel[kernel_key] = kernel_name
            subs_name = kernel_name if config.triton.unique_kernel_names else "akg_"
            compile_wrapper = IndentedBuffer()
            if mode == "auto_fallback":
                src_code = src_code.replace("MODEL_NAME", kernel_name)
                _basename, _, kernel_path = get_path(code_hash(src_code.strip()), "py")
            
                compile_wrapper.writeline(f"async_compile.akg_auto_fallback({subs_name!r}, '''")
                compile_wrapper.splice(src_code, strip=True)
                compile_wrapper.writeline(f"''', kernel_meta={kernel_meta})")

                metadata_comment = f"# kernel path: {kernel_path}"
                origins, detailed_origins = get_kernel_metadata(mlir_kernel._snodes, wrapper)
                metadata_comment += "\n" + origins + "\n" + detailed_origins
                wrapper.define_kernel(
                    kernel_name, compile_wrapper.getvalue(), metadata_comment
                )

                if metrics.is_metric_table_enabled("kernel_metadata"):
                    metrics.log_kernel_metadata(kernel_name, kernel_path, src_code)
            elif mode == "complete_fallback":
                compile_wrapper.writeline(f"async_compile.import_fx({kernel_name!r}, kernel_meta={kernel_meta})")
                metadata_comment = f'"""\n{mlir_kernel._gm.print_readable(print_output=False)}\n"""'
                wrapper.define_kernel(kernel_name, compile_wrapper.getvalue(), metadata_comment)
            else:
                # default 模式: TODO
                src_code = src_code.replace("MODEL_NAME", kernel_name)
                _basename, _, kernel_path = get_path(code_hash(src_code.strip()), "py")
                compile_wrapper.writeline(f"async_compile.akg_auto_fallback({subs_name!r}, '''")
                compile_wrapper.splice(src_code, strip=True)
                compile_wrapper.writeline(f"''', kernel_meta={kernel_meta})")

                metadata_comment = f"# kernel path: {kernel_path}"
                origins, detailed_origins = get_kernel_metadata(mlir_kernel._snodes, wrapper)
                metadata_comment += "\n" + origins + "\n" + detailed_origins
                wrapper.define_kernel(
                    kernel_name, compile_wrapper.getvalue(), metadata_comment
                )

                if metrics.is_metric_table_enabled("kernel_metadata"):
                    metrics.log_kernel_metadata(kernel_name, kernel_path, src_code)

            if mode in ["complete_fallback", "auto_fallback"]:
                cache_root = ensure_cache_dir()
                dump_path = os.path.join(
                    cache_root, 
                    anir_config.traced_graph_cache or "traced_graph_cache", 
                    str(current_device.index), 
                    traced_graph_hash
                )
                if not os.path.exists(dump_path):
                    os.makedirs(dump_path, exist_ok=True)
                    to_folder(mlir_kernel._gm, dump_path, graph_hash=traced_graph_hash, module_name=traced_graph_hash)
                    print("[AKG] traced graph dumped to:", dump_path, flush=True)
                    print("[AKG] dump_path entries:", os.listdir(dump_path), flush=True)

        return kernel_name