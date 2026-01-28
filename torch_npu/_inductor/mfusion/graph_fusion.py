import os
import logging

import torch
from torch.fx import Graph, GraphModule, Node
from typing import Optional
from torch._inductor import config as inductor_config
from torch._inductor.codegen.common import IndentedBuffer
from torch._inductor.codegen.simd import code_hash
from torch._inductor.codegen.wrapper import PythonWrapperCodegen, pexpr
from torch._inductor.virtualized import V

from torch_npu._inductor.dvm.graph_build import DvmCodegenInterpreter

from torch_npu._inductor.ascend_npu_ir.ascend_npu_ir.npu.utils import is_fx_dynamic


logger = logging.getLogger(__name__)


def _is_mfusion_op(fallback_kernel) -> bool:
    op_overload = getattr(fallback_kernel, "op_overload", None)
    if op_overload is None:
        return False
    if getattr(op_overload, "namespace", None) == "mfusion":
        return True
    name = getattr(op_overload, "_name", "")
    return isinstance(name, str) and name.startswith("mfusion::")


def _ensure_graph_module(orig_graph) -> Optional[GraphModule]:
    if isinstance(orig_graph, GraphModule):
        return orig_graph
    if isinstance(orig_graph, Graph):
        return GraphModule(torch.nn.Module(), orig_graph)
    return None


def _get_mfusion_orig_graph(fallback_kernel) -> Optional[GraphModule]:
    op_overload = getattr(fallback_kernel, "op_overload", None)
    orig_graph = getattr(op_overload, "__orig_graph__", None)
    if orig_graph is None and hasattr(op_overload, "_op"):
        orig_graph = getattr(op_overload._op, "__orig_graph__", None)
    return _ensure_graph_module(orig_graph)


def _get_mfusion_mlir(fallback_kernel) -> Optional[str]:
    origin_node = fallback_kernel.get_origin_node()
    if origin_node is None or not origin_node.args:
        return None
    mlir_arg = origin_node.args[0]
    if isinstance(mlir_arg, str):
        return mlir_arg
    if isinstance(mlir_arg, Node):
        if mlir_arg.op == "get_attr":
            gm = origin_node.graph.owning_module
            return getattr(gm, mlir_arg.target, None)
    return None


def _layout_get_size(layout):
    if hasattr(layout, "size"):
        return layout.size
    if hasattr(layout, "get_size"):
        return layout.get_size()
    return None


def _layout_get_stride(layout):
    if hasattr(layout, "stride"):
        return layout.stride
    if hasattr(layout, "get_stride"):
        return layout.get_stride()
    return None


def _layout_get_dtype(layout):
    if hasattr(layout, "dtype"):
        return layout.dtype
    if hasattr(layout, "get_dtype"):
        return layout.get_dtype()
    return None


def _is_none_layout(layout) -> bool:
    return layout is None or layout.__class__.__name__ == "NoneLayout"


def _normalize_output_layouts(layout) -> list:
    if _is_none_layout(layout):
        return []
    if isinstance(layout, (list, tuple)):
        return list(layout)
    layouts = getattr(layout, "layouts", None)
    if layouts is not None:
        return list(layouts)
    return [layout]


def _format_sympy_list(items) -> str:
    return "[" + ", ".join(pexpr(item) for item in items) + "]"


def mfusion_graph_fusion(graph: Graph) -> None:
    gm: GraphModule = graph.owning_module
    from mfusion.torch.inductor import fuse_and_optimize

    from torch_npu._inductor.mfusion.fx_mlir_converter.fx_importer import (
        import_mlir_module_from_fx,
    )
    from torch_npu._inductor.mfusion.fx_mlir_converter.fx_exporter import (
        export_mlir_module_to_fx,
    )
    from torch_mlir import ir as mlir_ir
    from torch_mlir.dialects import torch as torch_d

    mlir_module = import_mlir_module_from_fx(gm)
    mlir_str = str(mlir_module)

    out = fuse_and_optimize(mlir_str)
    assert out is not None, "mfusion fuse output must not be None"
    assert isinstance(out, str), "mfusion fuse output must be a string"

    with mlir_ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        torch_d.register_dialect(ctx)
        out_module = mlir_ir.Module.parse(out)

    out_gm = export_mlir_module_to_fx(out_module)

    if out_gm is not gm:
        gm.graph = out_gm.graph
    gm.recompile()


def _emit_mfusion_dvm_codegen(self, fallback_kernel, args, sub_gm: GraphModule) -> None:
    cg = DvmCodegenInterpreter(sub_gm, ktype="split")
    cg.run()
    kernel_name = f"mfusion_dvm_{self.next_kernel_suffix()}"
    code = cg.code.getvalue().replace(cg.KERNEL_NAME_PLACEHOLDER, kernel_name)
    self.header.splice(code)

    buf_name = fallback_kernel.get_name()
    args_list = list(args[1:])
    if len(args_list) != len(cg.cont_flag_input):
        raise RuntimeError(
            "mfusion dvm codegen arg mismatch: "
            f"{len(args_list)} vs {len(cg.cont_flag_input)}"
        )
    for i, no_trans in enumerate(cg.cont_flag_input):
        if not no_trans:
            args_list[i] += ".contiguous()"
    for i, trans in enumerate(cg.need_trans_input):
        if trans:
            args_list[i] += ".mT"
    self.writeline(f"{buf_name} = {kernel_name}({', '.join(args_list)})")
    self.add_import_once("from torch_npu._inductor import dvm")


def _define_mfusion_akg_kernel(self, mlir: str, num_outputs: int, sub_gm: GraphModule):
    # Ref: ascend_npu_ir/.../npu/codegen/akg.py AkgCompiler
    # Ref: ascend_npu_ir/.../codecache.py akg_auto_fallback (uses AkgCompiler.compile)
    src_key = code_hash(mlir.strip())
    kernel_name = self.src_to_kernel.get(src_key, None)
    if kernel_name is not None:
        # Kernel already generated, return the name directly
        return kernel_name

    kernel_name = f"mfusion_akg_{src_key}"
    self.src_to_kernel[src_key] = kernel_name

    # Ref: ascend_npu_ir/.../npu/codegen/akg.py AkgScheduling.define_kernel
    # kernel_meta uses current device + dynamic flag
    current_device = V.graph.get_current_device_or_throw()
    is_dynamic = is_fx_dynamic(sub_gm)
    kernel_meta = {
        "device_str": current_device.type,
        "device_index": current_device.index,
        "kernel_name": kernel_name,
        "num_outputs": num_outputs,
        "dynamic": is_dynamic,
    }
    # Ref: ascend_npu_ir/.../npu/codegen/wrapper.py write_header
    # ensure AkgCompiler import once (non-mlir-backend wrapper)
    self.add_import_once(
        "from torch_npu._inductor.ascend_npu_ir.ascend_npu_ir.npu.codegen.akg "
        "import AkgCompiler"
    )
    # Ref: ascend_npu_ir/.../codecache.py akg_auto_fallback
    # compile MLIR via AkgCompiler.compile
    compile_wrapper = IndentedBuffer()
    compile_wrapper.writeline(f"{kernel_name} = AkgCompiler(kernel_meta={kernel_meta})")
    compile_wrapper.writeline(f"{kernel_name}.compile('''")
    compile_wrapper.splice(mlir, strip=True)
    compile_wrapper.writeline("''')")
    self.header.splice(compile_wrapper.getvalue())
    return kernel_name


def _emit_mfusion_akg_codegen(self, fallback_kernel, args, sub_gm: GraphModule) -> None:
    mlir = _get_mfusion_mlir(fallback_kernel)
    if not mlir:
        raise RuntimeError("mfusion custom_op has no mlir string input")

    # Ref: torch._inductor.codegen.wrapper generate_extern_kernel_alloc
    # outputs are inferred from fallback kernel layout
    output_layouts = _normalize_output_layouts(fallback_kernel.layout)
    if not output_layouts:
        raise RuntimeError("mfusion custom_op has no tensor outputs")

    kernel_name = _define_mfusion_akg_kernel(
        self, mlir, num_outputs=len(output_layouts), sub_gm=sub_gm
    )

    suffix = self.next_kernel_suffix()
    # Ref: ascend_npu_ir/.../npu/codegen/wrapper.py generate_kernel_call
    # Match MLIR backend kernel calling convention:
    #   kernel.run(*inputs, *outputs, stream=streamX)
    #
    # In non-mlir-backend, wrapper may be `PythonWrapperCodegen` / `NPUWrapperCodeGen`,
    # which may not have `write_get_raw_stream`. So we:
    #   - Ensure `get_raw_stream` import exists via `write_triton_header_once()`
    #   - Emit a per-call stream var via `get_raw_stream(device_index)`
    #   - Set device context once in header to match MLIR wrapper behavior.
    try:
        device_index = V.graph.scheduler.current_device.index  # type: ignore[union-attr]
    except Exception:
        device_index = V.graph.get_current_device_or_throw().index
    device_index = device_index if device_index is not None else 0

    # Ref: ascend_npu_ir/.../npu/codegen/wrapper.py write_triton_header_once
    # Ref: ascend_npu_ir/.../npu/codegen/wrapper.py write_get_raw_stream
    # Ensure `get_raw_stream` is importable in generated wrapper code.
    # NPU MLIR wrapper does this in `write_triton_header_once()` / `write_get_raw_stream()`,
    # but mfusion can run under the default (non-mlir-backend) wrapper as well.
    self.write_triton_header_once()
    self.add_import_once(V.graph.device_ops.import_get_raw_stream_as("get_raw_stream"))
    self.add_import_once("import torch")
    self.add_import_once("import torch_npu")

    # Ref: ascend_npu_ir/.../npu/codegen/wrapper.py write_get_raw_stream
    # mirror set_device in header (dedup per device)
    if not hasattr(self, "_mfusion_set_device_done"):
        self._mfusion_set_device_done = set()
    if device_index not in self._mfusion_set_device_done:
        self.header.writeline(f"torch_npu.npu.set_device({device_index})")
        self._mfusion_set_device_done.add(device_index)

    stream_var = f"_mfusion_stream_{suffix}"
    self.writeline(f"{stream_var} = get_raw_stream({device_index})")
    device_expr = f"torch.device('npu', {device_index})"

    # Ref: torch._inductor.codegen.wrapper / memory_planning output allocation
    # allocate outputs explicitly for fallback path
    out_names: list[str] = []
    for i, layout in enumerate(output_layouts):
        size = _layout_get_size(layout)
        stride = _layout_get_stride(layout)
        dtype = _layout_get_dtype(layout)
        if size is None or stride is None or dtype is None:
            raise RuntimeError(
                "mfusion custom_op output layout missing size/stride/dtype"
            )
        size_expr = _format_sympy_list(size)
        stride_expr = _format_sympy_list(stride)
        out_name = f"mfusion_out_{suffix}_{i}"
        out_names.append(out_name)
        self.writeline(
            f"{out_name} = torch.empty_strided({size_expr}, {stride_expr}, "
            f"device={device_expr}, dtype={dtype!r})"
        )

    args_list = list(args[1:])
    call_args = ", ".join([*args_list, *out_names])
    self.writeline(f"{kernel_name}.run({call_args}, stream={stream_var})")

    buf_name = fallback_kernel.get_name()
    if len(out_names) == 1:
        self.writeline(f"{buf_name} = {out_names[0]}")
    else:
        self.writeline(f"{buf_name} = ({', '.join(out_names)})")


def _mfusion_generate_fallback_kernel(self, fallback_kernel, args) -> None:
    if not _is_mfusion_op(fallback_kernel):
        return MFusionPatch._orig_generate_fallback_kernel(self, fallback_kernel, args)

    sub_gm = _get_mfusion_orig_graph(fallback_kernel)
    if sub_gm is None:
        raise RuntimeError("mfusion custom_op has no __orig_graph__")
    use_akg = os.getenv("TORCHINDUCTOR_USE_AKG", "0") == "1"
    try:
        if use_akg:
            _emit_mfusion_akg_codegen(self, fallback_kernel, args, sub_gm)
        else:
            _emit_mfusion_dvm_codegen(self, fallback_kernel, args, sub_gm)
    except Exception as exc:
        logger.warning("mfusion codegen fallback to original path: %s", exc)
        return MFusionPatch._orig_generate_fallback_kernel(self, fallback_kernel, args)


class MFusionPatch:
    _enabled = False
    _orig_generate_fallback_kernel = None
    _orig_post_grad_custom_post_pass = None

    @staticmethod
    def enable() -> None:
        if not MFusionPatch._enabled:
            MFusionPatch._orig_generate_fallback_kernel = (
                PythonWrapperCodegen.generate_fallback_kernel
            )
            MFusionPatch._orig_post_grad_custom_post_pass = (
                inductor_config.post_grad_custom_post_pass
            )
            PythonWrapperCodegen.generate_fallback_kernel = (
                _mfusion_generate_fallback_kernel
            )
            inductor_config.post_grad_custom_post_pass = mfusion_graph_fusion
            MFusionPatch._enabled = True

    @staticmethod
    def disable() -> None:
        if not MFusionPatch._enabled:
            return
        PythonWrapperCodegen.generate_fallback_kernel = (
            MFusionPatch._orig_generate_fallback_kernel
        )
        inductor_config.post_grad_custom_post_pass = (
            MFusionPatch._orig_post_grad_custom_post_pass
        )
        MFusionPatch._enabled = False

    def __enter__(self) -> "MFusionPatch":
        MFusionPatch.enable()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        MFusionPatch.disable()
        return False
