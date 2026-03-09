import os
import copy
import logging
import operator
from contextlib import nullcontext

import torch
from torch.fx import Graph, GraphModule, Node
from typing import Optional, Any
from torch._inductor import config as inductor_config
from torch._inductor.codegen.common import IndentedBuffer
from torch._inductor.codegen.simd import code_hash
from torch._inductor.codegen.wrapper import PythonWrapperCodegen, pexpr
from torch._inductor.virtualized import V

from torch_npu._inductor.dvm.graph_build import DvmCodegenInterpreter
from torch_npu._inductor.ascend_npu_ir.ascend_npu_ir import config as anir_config
from torch_npu._inductor.ascend_npu_ir.ascend_npu_ir.npu.utils import (
    modify_gm_for_acc_comp,
    npu_cast_to_prim_cast,
    scalarize_tensor_ops_on_scalars,
)

from torch_npu._inductor.mfusion import subgraph_registry
from torch_npu._inductor.mfusion.logging_utils import get_mfusion_log_level


logger = logging.getLogger(__name__)
logger.setLevel(get_mfusion_log_level())
_MISSING_META = object()


def _mfusion_has_matmul(gm: GraphModule) -> bool:
    aten = torch.ops.aten
    for node in gm.graph.nodes:
        if node.op != "call_function":
            continue
        if node.target in (aten.mm.default, aten.bmm.default, aten.addmm.default):
            return True
    return False


def _mfusion_meta_summary(obj: Any, max_list_items: int = 8) -> Any:
    try:
        if isinstance(obj, torch.Tensor):
            # Works for FakeTensor as well (subclass of Tensor).
            return {
                "type": type(obj).__name__,
                "dtype": str(getattr(obj, "dtype", None)),
                "device": str(getattr(obj, "device", None)),
                "shape": list(getattr(obj, "shape", ())),
                "stride": list(obj.stride()) if hasattr(obj, "stride") else None,
                "requires_grad": bool(getattr(obj, "requires_grad", False)),
            }
        if isinstance(obj, (torch.SymInt, torch.SymBool, torch.SymFloat)):
            return {"type": type(obj).__name__, "repr": str(obj)}
        if isinstance(obj, (int, float, bool, str)) or obj is None:
            return obj
        if isinstance(obj, (list, tuple)):
            items = [_mfusion_meta_summary(x, max_list_items=max_list_items) for x in obj[:max_list_items]]
            if len(obj) > max_list_items:
                items.append(f"...(+{len(obj) - max_list_items} more)")
            return items
        if isinstance(obj, dict):
            # Avoid overly verbose dumps.
            out = {}
            for i, (k, v) in enumerate(obj.items()):
                if i >= max_list_items:
                    out["..."] = f"+{len(obj) - max_list_items} more keys"
                    break
                out[str(k)] = _mfusion_meta_summary(v, max_list_items=max_list_items)
            return out
        return {"type": type(obj).__name__, "repr": repr(obj)[:300]}
    except Exception as exc:
        return {"type": type(obj).__name__, "error": repr(exc)}


def _mfusion_safe_repr(obj: Any, max_len: int = 240) -> str:
    try:
        text = repr(obj)
    except Exception as exc:
        text = f"<repr_failed: {type(obj).__name__}: {exc!r}>"
    if len(text) > max_len:
        return text[:max_len] + "...(truncated)"
    return text


def _mfusion_safe_graph_module_text(gm: GraphModule) -> str:
    try:
        return gm.print_readable(print_output=False)
    except Exception as exc:
        return "GraphModule.print_readable failed. " f"error_type={type(exc).__name__}, error={exc!r}, graph={gm.graph}"


def _extract_subgraph_name_from_arg(arg: Any, gm: Optional[GraphModule]) -> Optional[str]:
    if isinstance(arg, str):
        return arg
    if isinstance(arg, Node) and arg.op == "get_attr" and gm is not None and isinstance(arg.target, str):
        return getattr(gm, arg.target, None)
    return None


def _get_subgraph_name_from_node(node: Node) -> str:
    if not node.args:
        raise RuntimeError(
            "mfusion custom_op missing subgraph_name arg. "
            f"node_name={node.name}, node_op={node.op}, "
            f"node_target={_mfusion_safe_repr(getattr(node, 'target', None))}, args_len=0"
        )

    raw_subgraph_name_arg = node.args[-1]
    gm = node.graph.owning_module
    subgraph_name = _extract_subgraph_name_from_arg(raw_subgraph_name_arg, gm)
    if not isinstance(subgraph_name, str) or not subgraph_name.strip():
        details = [
            f"node_name={node.name}",
            f"node_op={node.op}",
            f"node_target={_mfusion_safe_repr(getattr(node, 'target', None))}",
            f"args_len={len(node.args)}",
            f"arg_type={type(raw_subgraph_name_arg).__name__}",
            f"arg_value={_mfusion_safe_repr(raw_subgraph_name_arg)}",
            f"resolved_type={type(subgraph_name).__name__}",
            f"resolved_value={_mfusion_safe_repr(subgraph_name)}",
        ]

        if isinstance(raw_subgraph_name_arg, str):
            if not raw_subgraph_name_arg.strip():
                details.append("arg_string_is_blank=True")
        elif isinstance(raw_subgraph_name_arg, Node):
            details.extend(
                [
                    f"arg_node_name={raw_subgraph_name_arg.name}",
                    f"arg_node_op={raw_subgraph_name_arg.op}",
                    f"arg_node_target={_mfusion_safe_repr(getattr(raw_subgraph_name_arg, 'target', None))}",
                ]
            )
            if raw_subgraph_name_arg.op == "get_attr":
                details.append(f"owning_module_present={gm is not None}")
                if gm is not None:
                    if isinstance(raw_subgraph_name_arg.target, str):
                        has_attr = hasattr(gm, raw_subgraph_name_arg.target)
                        details.append(f"gm_has_attr={has_attr}")
                        if has_attr:
                            attr_val = getattr(gm, raw_subgraph_name_arg.target)
                            details.append(f"gm_attr_value={_mfusion_safe_repr(attr_val)}")
                    else:
                        details.append("arg_get_attr_target_is_not_str=True")
            else:
                details.append("arg_node_is_not_get_attr=True")

        raise RuntimeError(
            "mfusion custom_op subgraph_name resolution failed. "
            "Expected last arg to be a non-empty str, or a get_attr node that resolves to one. " + ", ".join(details)
        )
    return subgraph_name


def _get_mfusion_payload_from_node(node: Node) -> subgraph_registry.Payload:
    subgraph_name = _get_subgraph_name_from_node(node)
    return subgraph_registry.get(subgraph_name)


def _propagate_subgraph_meta_from_main(gm: GraphModule) -> None:
    from torch.fx.passes.fake_tensor_prop import FakeTensorProp

    for node in gm.graph.nodes:
        if node.op != "call_function":
            continue
        target = node.target
        op_name = getattr(target, "_name", None)
        if not (isinstance(op_name, str) and op_name.startswith("mfusion::")):
            continue
        payload = _get_mfusion_payload_from_node(node)
        sub_gm = payload.fx_gm

        fake_inputs: list[Any] = []
        for arg in node.args[:-1]:
            if isinstance(arg, Node):
                fake_inputs.append(arg.meta.get("val"))
            else:
                fake_inputs.append(arg)
        assert fake_inputs is not None, "invalid fake_inputs"
        FakeTensorProp(sub_gm).propagate(*fake_inputs)


def _resolve_main_input_meta(arg: Any, gm: GraphModule) -> Any:
    if not isinstance(arg, Node):
        return arg

    meta_val = arg.meta.get("val", _MISSING_META)
    if meta_val is not _MISSING_META:
        return meta_val

    if arg.op == "get_attr" and isinstance(arg.target, str) and hasattr(gm, arg.target):
        return getattr(gm, arg.target)

    raise RuntimeError(
        "mfusion v2 meta propagate: missing input meta val. "
        f"arg_name={arg.name}, arg_op={arg.op}, arg_target={_mfusion_safe_repr(getattr(arg, 'target', None))}"
    )


def _resolve_main_output_meta(mfusion_node: Node) -> Any:
    meta_val = mfusion_node.meta.get("val", _MISSING_META)
    if meta_val is not _MISSING_META:
        return meta_val

    getitem_meta: dict[int, Any] = {}
    for user in mfusion_node.users:
        if not (
            user.op == "call_function"
            and user.target == operator.getitem
            and len(user.args) >= 2
            and user.args[0] is mfusion_node
            and isinstance(user.args[1], int)
        ):
            continue
        idx = user.args[1]
        out_val = user.meta.get("val", _MISSING_META)
        if out_val is _MISSING_META:
            raise RuntimeError(
                "mfusion v2 meta propagate: missing getitem output meta val. "
                f"mfusion_node={mfusion_node.name}, getitem_node={user.name}, index={idx}"
            )
        getitem_meta[idx] = out_val

    if getitem_meta:
        max_idx = max(getitem_meta.keys())
        expected_indices = set(range(max_idx + 1))
        if set(getitem_meta.keys()) != expected_indices:
            raise RuntimeError(
                "mfusion v2 meta propagate: getitem output indices are not contiguous. "
                f"mfusion_node={mfusion_node.name}, indices={sorted(getitem_meta.keys())}"
            )
        return tuple(getitem_meta[i] for i in range(max_idx + 1))

    raise RuntimeError(
        "mfusion v2 meta propagate: missing mfusion output meta val. " f"mfusion_node={mfusion_node.name}"
    )


def _assign_subgraph_output_meta(sub_out_spec: Any, out_val: Any, node_name: str) -> None:
    if isinstance(sub_out_spec, Node):
        sub_out_spec.meta["val"] = out_val
        return

    if isinstance(sub_out_spec, (tuple, list)):
        if not isinstance(out_val, (tuple, list)):
            raise RuntimeError(
                "mfusion v2 meta propagate: output type mismatch. "
                f"mfusion_node={node_name}, sub_output_type={type(sub_out_spec).__name__}, "
                f"main_output_type={type(out_val).__name__}"
            )
        if len(sub_out_spec) != len(out_val):
            raise RuntimeError(
                "mfusion v2 meta propagate: output length mismatch. "
                f"mfusion_node={node_name}, sub_output_len={len(sub_out_spec)}, main_output_len={len(out_val)}"
            )
        for s_item, m_item in zip(sub_out_spec, out_val):
            _assign_subgraph_output_meta(s_item, m_item, node_name)
        return

    if sub_out_spec is None:
        if out_val is not None:
            raise RuntimeError("mfusion v2 meta propagate: output none mismatch. " f"mfusion_node={node_name}")
        return

    raise RuntimeError(
        "mfusion v2 meta propagate: unsupported subgraph output leaf. "
        f"mfusion_node={node_name}, leaf_type={type(sub_out_spec).__name__}"
    )


def _propagate_subgraph_meta_from_main_v2(gm: GraphModule) -> None:
    for node in gm.graph.nodes:
        if node.op != "call_function":
            continue
        target = node.target
        op_name = getattr(target, "_name", None)
        if not (isinstance(op_name, str) and op_name.startswith("mfusion::")):
            continue

        payload = _get_mfusion_payload_from_node(node)
        sub_gm = payload.fx_gm
        subgraph_name = _get_subgraph_name_from_node(node)

        sub_placeholders = [n for n in sub_gm.graph.nodes if n.op == "placeholder"]
        main_inputs = list(node.args[:-1])
        if len(sub_placeholders) != len(main_inputs):
            raise RuntimeError(
                "mfusion v2 meta propagate: placeholder count mismatch. "
                f"subgraph_name={subgraph_name}, node={node.name}, "
                f"sub_placeholders={len(sub_placeholders)}, main_inputs={len(main_inputs)}"
            )

        for sub_ph, in_arg in zip(sub_placeholders, main_inputs):
            sub_ph.meta["val"] = _resolve_main_input_meta(in_arg, gm)

        sub_output_node = next((n for n in sub_gm.graph.nodes if n.op == "output"), None)
        if sub_output_node is None or not sub_output_node.args:
            raise RuntimeError(
                "mfusion v2 meta propagate: subgraph output node not found or invalid. "
                f"subgraph_name={subgraph_name}, node={node.name}"
            )

        main_output_val = _resolve_main_output_meta(node)
        _assign_subgraph_output_meta(sub_output_node.args[0], main_output_val, node.name)


def _mfusion_print_banner(title: str) -> None:
    print("=" * 100)
    print(title)
    print("=" * 100)


def _mfusion_print_fx_graph(gm: GraphModule, title: str) -> None:
    _mfusion_print_banner(title)
    gm.print_readable()
    gm.graph.print_tabular()
    print("=" * 100)


def _mfusion_print_mlir(mlir_text: str, title: str) -> None:
    _mfusion_print_banner(title)
    print(mlir_text)
    print("=" * 100)


def _is_mfusion_op(fallback_kernel) -> bool:
    logger.debug('is_mfusion_op: %s', fallback_kernel.op_overload._name)
    return fallback_kernel.op_overload._name.startswith("mfusion::")
    # op_overload = getattr(fallback_kernel, "op_overload", None)
    # if op_overload is None:
    #     return False
    # if getattr(op_overload, "namespace", None) == "mfusion":
    #     return True
    # name = getattr(op_overload, "_name", "")
    # return isinstance(name, str) and name.startswith("mfusion::")


def _ensure_graph_module(orig_graph) -> Optional[GraphModule]:
    if isinstance(orig_graph, GraphModule):
        return orig_graph
    if isinstance(orig_graph, Graph):
        return GraphModule(torch.nn.Module(), orig_graph)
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


def _build_mfusion_akg_mlir_from_fx(gm: GraphModule) -> str:
    from torch_mlir.compiler_utils import OutputType
    from torch_mlir.fx import stateless_fx_import

    gm_for_codegen = copy.deepcopy(gm)
    gm_with_prim_cast = npu_cast_to_prim_cast(gm_for_codegen)
    if anir_config.online_acc_comp:
        modify_gm_for_acc_comp(gm_for_codegen)

    scalarize_tensor_ops_on_scalars(gm_with_prim_cast)
    logger.debug(
        "mfusion akg codegen fx graph module before stateless_fx_import:\n%s",
        _mfusion_safe_graph_module_text(gm_with_prim_cast),
    )

    code = IndentedBuffer()
    mlir_module = stateless_fx_import(
        gm_with_prim_cast, output_type=OutputType.LINALG_ON_TENSORS, model_name="MODEL_NAME"
    )
    code.splice(str(mlir_module))
    mlir_text = code.getvalue()
    logger.debug("mfusion akg generated mlir:\n%s", mlir_text)
    return mlir_text

def _graph_output_has_none(gm: GraphModule) -> bool:
    """True if the graph output tuple contains any None (e.g. backward grad_outputs)."""
    for node in gm.graph.nodes:
        if node.op == "output":
            args = node.args[0]
            if not isinstance(args, (list, tuple)):
                args = [args]
            return any(a is None for a in args)
    return False

def mfusion_graph_fusion(graph: Graph) -> None:
    from torch_npu._inductor.mfusion.fx_mlir_converter.fx_importer import import_mlir_module_from_fx
    from torch_npu._inductor.mfusion.fx_mlir_converter.fx_exporter import export_mlir_module_to_fx
    from torch_mlir import ir as mlir_ir
    from torch_mlir.dialects import torch as torch_d

    gm: GraphModule = graph.owning_module

    # Record original output structure when output contains None (restore after roundtrip so backward returns correct count)
    original_output_args = None
    valid_positions = None
    output_node_pre = next((n for n in gm.graph.nodes if n.op == "output"), None)
    if output_node_pre:
        args_pre = output_node_pre.args[0]
        args_pre = list(args_pre) if isinstance(args_pre, (list, tuple)) else [args_pre]
        if any(a is None for a in args_pre):
            original_output_args = args_pre
            valid_positions = [i for i, a in enumerate(args_pre) if a is not None]

    # 0.Extract inputs for metadata restoration
    example_inputs = [node.meta.get("val") for node in graph.nodes if node.op == "placeholder"]
    _mfusion_print_fx_graph(gm, "# Before fx -> torch-mlir, FX Graph:")

    # 1.fx -> torch-mlir
    mlir_module = import_mlir_module_from_fx(gm)
    mlir_str = str(mlir_module)
    _mfusion_print_mlir(mlir_str, "# After torch-mlir -> fx, MLIR Module:")

    # 2.graph fusion
    from mfusion.torch.inductor import fuse_and_optimize

    fused_mlir_str = fuse_and_optimize(mlir_str)
    assert fused_mlir_str is not None, "mfusion fuse output must not be None"
    assert isinstance(fused_mlir_str, str), "mfusion fuse output must be a string"

    # 3.torch-mlir -> fx
    with mlir_ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        torch_d.register_dialect(ctx)
        out_module = mlir_ir.Module.parse(fused_mlir_str)
    out_gm = export_mlir_module_to_fx(out_module)

    assert out_gm is not None and out_gm is not gm
    gm.graph = out_gm.graph
    tokens = subgraph_registry.pop_owner_tokens(out_gm)
    subgraph_registry.attach_tokens(gm, tokens)
    # Restore original output count by padding None at positions that were None (AOT backward expects fixed count)
    if original_output_args is not None and valid_positions is not None:
        out_node = next((n for n in gm.graph.nodes if n.op == "output"), None)
        if out_node:
            current = out_node.args[0]
            current = list(current) if isinstance(current, (list, tuple)) else [current]
            if len(current) == len(valid_positions) and len(original_output_args) > len(valid_positions):
                new_output_list = [None] * len(original_output_args)
                for j, i in enumerate(valid_positions):
                    new_output_list[i] = current[j]
                out_node.args = (tuple(new_output_list),)
    _mfusion_print_fx_graph(gm, "# After torch-mlir -> fx, FX Graph:")

    # 4.restore meta info
    if example_inputs and all(x is not None for x in example_inputs):
        from torch.fx.passes.fake_tensor_prop import FakeTensorProp

        mode = nullcontext()
        for x in example_inputs:
            if hasattr(x, "fake_mode"):
                mode = x.fake_mode
                break
        with mode:
            FakeTensorProp(gm).propagate(*example_inputs)
    use_subgraph_meta_v2 = os.getenv("MFUSION_USE_SUBGRAPH_META_V2", "0") == "1"
    if use_subgraph_meta_v2:
        try:
            _propagate_subgraph_meta_from_main_v2(gm)
        except Exception as exc:
            logger.warning(
                "MFUSION_USE_SUBGRAPH_META_V2=1 but v2 meta propagation failed. "
                "fallback to _propagate_subgraph_meta_from_main. "
                "error_type=%s, error=%s",
                type(exc).__name__,
                exc,
            )
            _propagate_subgraph_meta_from_main(gm)
    else:
        _propagate_subgraph_meta_from_main(gm)
    gm.recompile()
    _mfusion_print_fx_graph(gm, "# After restore meta, FX Graph:")

    gm.recompile()


def _emit_mfusion_dvm_codegen(self, fallback_kernel, args, sub_gm: GraphModule, payload) -> None:
    # payload is already passed in from caller
    sub_gm._mfusion = True
    ktype = "mix" if _mfusion_has_matmul(sub_gm) else "vector"
    cg = DvmCodegenInterpreter(sub_gm, ktype=ktype, is_dynamic=payload.is_dynamic)
    cg.run()
    kernel_name = f"mfusion_dvm_{self.next_kernel_suffix()}"
    code = cg.code.getvalue().replace(cg.KERNEL_NAME_PLACEHOLDER, kernel_name)
    self.header.splice(code)

    logger.debug('dvm codegen: %s', code)

    buf_name = fallback_kernel.get_name()
    args_list = list(args[:-1])
    if len(args_list) != len(cg.cont_flag_input):
        raise RuntimeError("mfusion dvm codegen arg mismatch: " f"{len(args_list)} vs {len(cg.cont_flag_input)}")
    for i, no_trans in enumerate(cg.cont_flag_input):
        if not no_trans:
            args_list[i] += ".contiguous()"
    for i, trans in enumerate(cg.need_trans_input):
        if trans:
            args_list[i] += ".mT"
    self.writeline(f"{buf_name} = {kernel_name}({', '.join(args_list)})")
    self.add_import_once("from torch_npu._inductor import dvm")


def _define_mfusion_akg_kernel(self, mlir: str, num_outputs: int, is_dynamic: bool):
    # Ref: ascend_npu_ir/.../npu/codegen/akg.py AkgCompiler
    # Ref: ascend_npu_ir/.../codecache.py akg_auto_fallback (uses AkgCompiler.compile)
    src_key = code_hash(mlir.strip())
    kernel_name = self.src_to_kernel.get(src_key, None)
    if kernel_name is not None:
        # Kernel already generated, return the name directly
        logger.info("mfusion akg kernel cache hit: kernel_name=%s, src_key=%s", kernel_name, src_key)
        return kernel_name

    existing_kernel_names = set(self.src_to_kernel.values())
    while True:
        kernel_name = f"mfusion_akg_{self.next_kernel_suffix()}"
        if kernel_name not in existing_kernel_names:
            break

    self.src_to_kernel[src_key] = kernel_name
    compile_mlir = mlir.replace("MODEL_NAME", kernel_name)

    # Ref: ascend_npu_ir/.../npu/codegen/akg.py AkgScheduling.define_kernel
    # kernel_meta uses current device + dynamic flag
    current_device = V.graph.get_current_device_or_throw()
    kernel_meta = {
        "device_str": current_device.type,
        "device_index": current_device.index,
        "kernel_name": kernel_name,
        "num_outputs": num_outputs,
        "dynamic": is_dynamic,
    }
    # Ref: ascend_npu_ir/.../npu/codegen/wrapper.py write_header
    # ensure AkgCompiler import once (non-mlir-backend wrapper)
    self.add_import_once("from torch_npu._inductor.ascend_npu_ir.ascend_npu_ir.npu.codegen.akg " "import AkgCompiler")
    # Ref: ascend_npu_ir/.../codecache.py akg_auto_fallback
    # compile MLIR via AkgCompiler.compile
    compile_wrapper = IndentedBuffer()
    compile_wrapper.writeline(f"{kernel_name} = AkgCompiler(kernel_meta={kernel_meta})")
    compile_wrapper.writeline(f"{kernel_name}.compile('''")
    compile_wrapper.splice(compile_mlir, strip=True)
    compile_wrapper.writeline("''')")
    compile_wrapper_code = compile_wrapper.getvalue()
    self.header.splice(compile_wrapper_code)
    logger.debug("mfusion akg generated python header for %s:\n%s", kernel_name, compile_wrapper_code)
    return kernel_name


def _emit_mfusion_akg_codegen(self, fallback_kernel, args, sub_gm: GraphModule, payload) -> None:
    # payload is already passed in from caller
    mlir = _build_mfusion_akg_mlir_from_fx(sub_gm)
    if not mlir:
        raise RuntimeError("mfusion custom_op failed to build akg mlir from fx_gm")
    logger.info(
        "mfusion akg mlir built: graph=%s, fallback_kernel=%s, is_dynamic=%s, mlir_size=%d",
        type(sub_gm).__name__,
        fallback_kernel.python_kernel_name,
        payload.is_dynamic,
        len(mlir),
    )

    # Ref: torch._inductor.ir.FallbackKernel.create / MultiOutput
    # fallback_kernel.layout is the aggregate output spec (typically MultiOutputLayout),
    # not the per-tensor layout we need for explicit output allocation here.
    # Pull layouts from each concrete tensor output instead.
    from torch._inductor import ir as inductor_ir

    tensor_outputs = []
    for out in fallback_kernel.outputs:
        if isinstance(out, inductor_ir.MultiOutput):
            tensor_outputs.append(out)
        else:
            raise RuntimeError(
                "mfusion akg codegen only supports tensor outputs. " f"got output type={type(out).__name__}"
            )

    output_layouts = [out.layout for out in tensor_outputs]
    if not output_layouts:
        raise RuntimeError("mfusion custom_op has no tensor outputs")

    kernel_name = _define_mfusion_akg_kernel(self, mlir, num_outputs=len(output_layouts), is_dynamic=payload.is_dynamic)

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
    if device_index is None:
        raise RuntimeError("mfusion akg codegen could not resolve a concrete device_index")
    logger.info(
        "mfusion akg preparing kernel: kernel_name=%s, num_outputs=%d, device_index=%s",
        kernel_name,
        len(output_layouts),
        device_index,
    )

    # Ref: ascend_npu_ir/.../npu/codegen/wrapper.py write_triton_header_once
    # Ref: ascend_npu_ir/.../npu/codegen/wrapper.py write_get_raw_stream
    # Ensure `get_raw_stream` is importable in generated wrapper code.
    # NPU MLIR wrapper does this in `write_triton_header_once()` / `write_get_raw_stream()`,
    # but mfusion can run under the default (non-mlir-backend) wrapper as well.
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

    wrapper_lines: list[str] = []

    def _writeline_and_record(line: str) -> None:
        wrapper_lines.append(line)
        self.writeline(line)

    stream_var = f"_mfusion_stream_{suffix}"
    _writeline_and_record(f"{stream_var} = get_raw_stream({device_index})")
    device_expr = f"torch.device('npu', {device_index})"

    # Ref: torch._inductor.codegen.wrapper / memory_planning output allocation
    # allocate outputs explicitly for fallback path
    out_names: list[str] = []
    for i, layout in enumerate(output_layouts):
        size = _layout_get_size(layout)
        stride = _layout_get_stride(layout)
        dtype = _layout_get_dtype(layout)
        if size is None or stride is None or dtype is None:
            raise RuntimeError("mfusion custom_op output layout missing size/stride/dtype")
        size_expr = _format_sympy_list(size)
        stride_expr = _format_sympy_list(stride)
        out_name = f"mfusion_out_{suffix}_{i}"
        out_names.append(out_name)
        _writeline_and_record(
            f"{out_name} = torch.empty_strided({size_expr}, {stride_expr}, " f"device={device_expr}, dtype={dtype!r})"
        )

    args_list = list(args[:-1])
    call_args = ", ".join([*args_list, *out_names])
    _writeline_and_record(f"{kernel_name}.run({call_args}, stream={stream_var})")

    buf_name = fallback_kernel.get_name()
    if len(out_names) == 1:
        _writeline_and_record(f"{buf_name} = {out_names[0]}")
    else:
        _writeline_and_record(f"{buf_name} = ({', '.join(out_names)})")

    logger.debug("mfusion akg generated python wrapper for %s:\n%s", kernel_name, "\n".join(wrapper_lines))


def _mfusion_generate_fallback_kernel(self, fallback_kernel, args) -> None:
    logger.debug('generate fallback kernel: %s', fallback_kernel)
    if not _is_mfusion_op(fallback_kernel):
        return MFusionPatch._orig_generate_fallback_kernel(self, fallback_kernel, args)

    logger.info('generate dvm/akg kernel: %s', fallback_kernel)

    # Get subgraph_name directly from args[-1], bypassing fallback_kernel.get_origin_node()
    if not args:
        raise RuntimeError(
            "mfusion fallback_kernel args is empty. "
            f"fallback_kernel={fallback_kernel.python_kernel_name}. "
            f"This indicates a bug in mfusion custom_op creation."
        )

    for i, arg in enumerate(args):
        logger.debug('arg %d: %s, type: %s, repr: %s', i, arg, type(arg), _mfusion_safe_repr(arg))
    subgraph_name = args[-1]

    # Handle case where subgraph_name may have been repr'd by inductor codegen
    # e.g., "'main_fused_0_'" or '"main_fused_0_"' instead of "main_fused_0_"
    if isinstance(subgraph_name, str):
        # Strip matching outer quotes (single or double)
        if (subgraph_name.startswith("'") and subgraph_name.endswith("'")) or (
            subgraph_name.startswith('"') and subgraph_name.endswith('"')
        ):
            original = subgraph_name
            subgraph_name = subgraph_name[1:-1]
            logger.debug('Stripped outer quotes from subgraph_name: %r -> %r', original, subgraph_name)

    if not isinstance(subgraph_name, str):
        raise RuntimeError(
            f"mfusion subgraph_name must be a string, but got {type(subgraph_name).__name__}: "
            f"{repr(subgraph_name)}. "
            f"args length={len(args)}, args={args}. "
            f"fallback_kernel={fallback_kernel.python_kernel_name}. "
            f"The last argument should be subgraph_name (str). "
            f"Please check mfusion custom_op definition."
        )

    if not subgraph_name.strip():
        raise RuntimeError(
            f"mfusion subgraph_name is empty or whitespace-only. "
            f"subgraph_name={repr(subgraph_name)}. "
            f"args={args}. "
            f"fallback_kernel={fallback_kernel.python_kernel_name}."
        )

    try:
        payload = subgraph_registry.get(subgraph_name)
    except Exception as exc:
        subgraph_registry.print_registry()
        raise RuntimeError(
            f"Failed to get mfusion payload for subgraph_name='{subgraph_name}'. "
            f"Error: {exc}. "
            f"fallback_kernel={fallback_kernel.python_kernel_name}. "
            f"Please verify that '{subgraph_name}' is registered in subgraph_registry."
        ) from exc

    try:
        sub_gm = _ensure_graph_module(payload.fx_gm)
        if sub_gm is None:
            raise RuntimeError(
                f"mfusion custom_op has no fx_gm. "
                f"subgraph_name='{subgraph_name}', "
                f"fallback_kernel={fallback_kernel.python_kernel_name}."
            )

        use_akg = os.getenv("TORCHINDUCTOR_USE_AKG", "0") == "1"
        if use_akg:
            logger.info(
                "mfusion entering akg codegen: subgraph_name=%s, fallback_kernel=%s, " "is_dynamic=%s, num_args=%d",
                subgraph_name,
                fallback_kernel.python_kernel_name,
                payload.is_dynamic,
                len(args),
            )
            _emit_mfusion_akg_codegen(self, fallback_kernel, args, sub_gm, payload)
        else:
            _emit_mfusion_dvm_codegen(self, fallback_kernel, args, sub_gm, payload)
    finally:
        try:
            subgraph_registry.pop(subgraph_name)
        except KeyError:
            logger.debug("mfusion registry cleanup skipped: subgraph_name '%s' already cleared", subgraph_name)


class MFusionPatch:
    _enabled = False
    _orig_generate_fallback_kernel = None
    _orig_post_grad_custom_post_pass = None

    @staticmethod
    def enable() -> None:
        if not MFusionPatch._enabled:
            MFusionPatch._orig_generate_fallback_kernel = PythonWrapperCodegen.generate_fallback_kernel
            MFusionPatch._orig_post_grad_custom_post_pass = inductor_config.post_grad_custom_post_pass
            PythonWrapperCodegen.generate_fallback_kernel = _mfusion_generate_fallback_kernel
            inductor_config.post_grad_custom_post_pass = mfusion_graph_fusion
            MFusionPatch._enabled = True

    @staticmethod
    def disable() -> None:
        if not MFusionPatch._enabled:
            return
        PythonWrapperCodegen.generate_fallback_kernel = MFusionPatch._orig_generate_fallback_kernel
        inductor_config.post_grad_custom_post_pass = MFusionPatch._orig_post_grad_custom_post_pass
        MFusionPatch._enabled = False

    def __enter__(self) -> "MFusionPatch":
        MFusionPatch.enable()
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        MFusionPatch.disable()
        return False
