"""Compile-time hook installation for GraphLowering.

Patches ``GraphLowering.__init__``, ``run_node``, and ``compile_to_module``
to extract graph metadata, build buffer mappings, and capture runtime call
arguments for deferred eager execution.
"""

from __future__ import annotations

import torch
from typing import Any, Callable
from collections import deque

from .schema import Patcher, KernelInfo, _GLOBAL_CTX
from .eager import extract_buffer_eager_value
from ._utils import dbg


# ------------------------------------------------------------------
# Graph hook installation
# ------------------------------------------------------------------

def install_graph_hook(patcher: Patcher, cpu_offload: bool):
    """Patch ``GraphLowering`` methods to extract compile-time metadata.

    Args:
        patcher: Patcher instance that manages monkey-patch lifecycle.
        cpu_offload: Whether to offload saved call args to CPU.
    """
    try:
        from torch._inductor.graph import GraphLowering
    except ImportError:
        print("[PrecisionSession] Cannot import GraphLowering, graph hook skipped")
        return

    real_args_queue: deque[list] = deque()

    # --- Hook aot_module_simplified to capture real flat args ---
    try:
        import torch._functorch.aot_autograd as _aot_mod
        import torch._dynamo.backends.common as _dynamo_common
        original_ams = _dynamo_common.aot_module_simplified

        def patched_ams(mod, args, **kw):
            if _GLOBAL_CTX.session is not None:
                real_args_queue.append(list(args))
                dbg(f"[aot_module_simplified] captured {len(args)} real_flat_args")
            return original_ams(mod, args, **kw)

        patcher.patch(_aot_mod, "aot_module_simplified", patched_ams)
        patcher.patch(_dynamo_common, "aot_module_simplified", patched_ams)
    except (ImportError, AttributeError):
        pass

    # --- Hook GraphLowering.__init__ ---
    original_init = GraphLowering.__init__

    def patched_init(gl_self, gm, *init_args, **init_kwargs):
        original_init(gl_self, gm, *init_args, **init_kwargs)
        session = _GLOBAL_CTX.session
        if session is None:
            return

        g_ctx = session.create_graph()
        _GLOBAL_CTX.current_graph = g_ctx
        g_ctx.graph_module = gm
        g_ctx.is_backward = gl_self.is_backward
        g_ctx.is_inference = getattr(gl_self, "is_inference", False)
        g_ctx.graph_type = gl_self.get_training_phase()

        graph_name = getattr(gl_self, "name", None)
        aot_id = getattr(gl_self, "aot_id", None)
        if graph_name is not None and aot_id is not None:
            g_ctx.graph_name = f"{graph_name}.{aot_id}"
        elif graph_name is not None:
            g_ctx.graph_name = graph_name

        dbg(
            f"[GraphLowering.__init__] graph_id={g_ctx.graph_id}, "
            f"type={g_ctx.graph_type}, nodes={sum(1 for _ in gm.graph.nodes)}"
        )

        g_ctx.is_dynamic = detect_dynamic(gm)

        if real_args_queue:
            raw = real_args_queue.popleft()
            if cpu_offload:
                g_ctx.real_flat_args = [
                    a.detach().to("cpu") if isinstance(a, torch.Tensor) else a
                    for a in raw
                ]
            else:
                g_ctx.real_flat_args = raw

    patcher.patch(GraphLowering, "__init__", patched_init)

    # --- Hook GraphLowering.run_node ---
    original_run_node = GraphLowering.run_node

    def patched_run_node(gl_self, node):
        g_ctx = _GLOBAL_CTX.current_graph
        buffers_before = (
            set(gl_self.name_to_buffer.keys()) if g_ctx else set()
        )
        result = original_run_node(gl_self, node)
        if g_ctx is not None:
            buffers_after = set(gl_self.name_to_buffer.keys())
            new_bufs = buffers_after - buffers_before

            mapper = g_ctx._buffer_mapper
            if mapper is None:
                from .buffer_mapping import BufferFxMapper
                mapper = BufferFxMapper()
                g_ctx._buffer_mapper = mapper
            if new_bufs:
                dbg(f"[run_node] {node.op}:{node.name} → new buffers: {sorted(new_bufs)}")
            else:
                dbg(f"[run_node] {node.op}:{node.name} → no new buffers")

            buf_origins: dict[str, Any] = {}
            for buf_name in new_bufs:
                buf = gl_self.name_to_buffer.get(buf_name)
                if buf is not None and hasattr(buf, "origins"):
                    buf_origins[buf_name] = buf.origins

            mapper.on_run_node(node, result, new_bufs, buf_origins)
            g_ctx.buffer_to_fx_node = mapper.buffer_to_fx_node
            g_ctx.buffer_to_value_spec = mapper.buffer_to_value_spec

            if g_ctx._eager_env is not None and new_bufs:
                for buf_name in new_bufs:
                    extract_buffer_eager_value(g_ctx, buf_name)
        return result

    patcher.patch(GraphLowering, "run_node", patched_run_node)

    # --- Hook GraphLowering.compile_to_module ---
    original_ctm = GraphLowering.compile_to_module

    def patched_compile_to_module(gl_self):
        mod = original_ctm(gl_self)
        g_ctx = _GLOBAL_CTX.current_graph
        if g_ctx is None or g_ctx.graph_module is None:
            return mod

        target_ctx = g_ctx
        original_call = mod.call

        def wrapped_call(args):
            if _GLOBAL_CTX.capture_active:
                if cpu_offload:
                    target_ctx._saved_call_args = [
                        a.detach().clone().to("cpu") if isinstance(a, torch.Tensor) else a
                        for a in args
                    ]
                else:
                    target_ctx._saved_call_args = [
                        a.detach().clone() if isinstance(a, torch.Tensor) else a
                        for a in args
                    ]
                dbg(
                    f"[CallCapture] graph {target_ctx.graph_id} "
                    f"({target_ctx.graph_type}): saved {len(args)} call args"
                    f"{' (cpu offloaded)' if cpu_offload else ''}"
                )
            result = original_call(args)
            if _GLOBAL_CTX.capture_active:
                try:
                    compiled_outs = _flatten_outputs(result)
                    if cpu_offload:
                        compiled_outs = [
                            t.detach().clone().to("cpu") if isinstance(t, torch.Tensor) else t
                            for t in compiled_outs
                        ]
                    else:
                        compiled_outs = [
                            t.detach().clone() if isinstance(t, torch.Tensor) else t
                            for t in compiled_outs
                        ]
                    target_ctx._compiled_outputs = compiled_outs
                    dbg(
                        f"[CallCapture] graph {target_ctx.graph_id}: "
                        f"saved {len(compiled_outs)} compiled outputs"
                    )
                except Exception as e:
                    dbg(f"[CallCapture] graph {target_ctx.graph_id}: failed to capture outputs: {e}")
            return result

        mod.call = wrapped_call
        return mod

    patcher.patch(GraphLowering, "compile_to_module", patched_compile_to_module)


# ------------------------------------------------------------------
# Dynamic shape detection
# ------------------------------------------------------------------

def detect_dynamic(gm) -> bool:
    """Return True if *gm* was traced with symbolic (dynamic) shapes."""
    for node in gm.graph.nodes:
        if node.op == "placeholder":
            example = node.meta.get("val")
            if example is None:
                example = node.meta.get("example_value")
            if isinstance(example, torch.Tensor):
                if any(not isinstance(s, int) for s in example.shape):
                    return True
    return False


# ------------------------------------------------------------------
# Output flattening helper
# ------------------------------------------------------------------

def _flatten_outputs(result) -> list:
    """Flatten compiled graph outputs into a flat list of tensors.

    Inductor compiled modules typically return a ``list[Tensor]``, but
    may also return a single tensor or a nested structure.
    """
    if isinstance(result, torch.Tensor):
        return [result]
    if isinstance(result, (list, tuple)):
        flat: list = []
        for item in result:
            if isinstance(item, torch.Tensor):
                flat.append(item)
            elif isinstance(item, (list, tuple)):
                flat.extend(_flatten_outputs(item))
        return flat
    return []


# ------------------------------------------------------------------
# define_kernel callback
# ------------------------------------------------------------------

def build_define_kernel_callback() -> Callable:
    """Create the callback for ``BackendAdapter.install_scheduling_hook``.

    Records kernel metadata (buffer names, arg_to_buffer) without
    performing any subgraph extraction or ref_func construction.

    Supports both Triton backends (which pass ``node_schedule`` and
    ``triton_kernel``) and MLIR/DVM backends (which pass
    ``mlir_kernel`` and may cache ``node_schedule`` via the adapter).
    """

    def on_define_kernel(node_schedule, kernel_name, graph_context,
                        arg_fx_mapping=None, triton_kernel=None,
                        arg_to_buffer=None, mlir_kernel=None):
        try:
            # ----------------------------------------------------------
            # Extract buffer names from node_schedule (works for all
            # backends when node_schedule is available).
            # ----------------------------------------------------------
            if node_schedule is not None:
                sched_nodes = [
                    item for item in node_schedule if hasattr(item, "node")
                ]
            else:
                sched_nodes = []

            # Fallback: if node_schedule was not available but we have an
            # mlir_kernel, extract scheduler nodes from it.
            if not sched_nodes and mlir_kernel is not None:
                snodes = getattr(mlir_kernel, "_snodes", None)
                if snodes:
                    sched_nodes = [s for s in snodes if hasattr(s, "node")]

            if not sched_nodes:
                return

            raw_output_buf_names = []
            for snode in sched_nodes:
                if hasattr(snode, "get_outputs"):
                    for buf in snode.get_outputs():
                        raw_output_buf_names.append(buf.get_name())

            if arg_to_buffer:
                mapped_bufs = set(arg_to_buffer.values())
                output_buf_names = [
                    b for b in raw_output_buf_names if b in mapped_bufs
                ]
            else:
                output_buf_names = raw_output_buf_names

            # Use node_schedule if available; otherwise fall back to
            # sched_nodes extracted from mlir_kernel._snodes.
            schedule_items = node_schedule if node_schedule is not None else sched_nodes

            input_buf_names: list[str] = []
            output_set = set(output_buf_names)
            for item in schedule_items:
                if not hasattr(item, "node"):
                    continue
                rw = getattr(item, "read_writes", None)
                if rw is None:
                    continue
                for dep in getattr(rw, "reads", []):
                    dep_name = getattr(dep, "name", None)
                    if isinstance(dep_name, str) and dep_name not in output_set and dep_name not in input_buf_names:
                        input_buf_names.append(dep_name)

            inplace_input_map: dict[str, str] = {}
            if triton_kernel is not None:
                from .backends import build_inplace_input_mapping
                inplace_input_map = build_inplace_input_mapping(
                    triton_kernel, input_buf_names
                )
            elif mlir_kernel is not None:
                mutated = getattr(mlir_kernel, "mutated_indices", None) or []
                call_args = getattr(mlir_kernel, "_call_args", None) or []
                num_outputs = getattr(mlir_kernel, "num_outputs", 0) or 0
                num_inputs = len(call_args) - num_outputs
                for idx in mutated:
                    if idx < num_inputs and idx < len(call_args):
                        arg_key = f"arg_{idx}"
                        buf_name = call_args[idx]
                        if isinstance(buf_name, str) and buf_name in set(input_buf_names):
                            inplace_input_map[arg_key] = buf_name

            kernel = KernelInfo(
                kernel_id=f"kernel_{graph_context.graph_id}_{graph_context.kernel_count}",
                kernel_name=kernel_name,
                graph_type=graph_context.graph_type,
                _output_buffer_names=output_buf_names,
                _input_buffer_names=input_buf_names,
                _arg_to_buffer=arg_to_buffer or {},
                _inplace_input_map=inplace_input_map,
            )

            graph_context.add_kernel(kernel)
            if _GLOBAL_CTX.session:
                _GLOBAL_CTX.session.kernel_count += 1
            dbg(
                f"[DefineKernel] {kernel.kernel_id} (name={kernel_name}): "
                f"in_bufs={input_buf_names}, out_bufs={output_buf_names}"
            )

        except Exception as e:
            print(f"[DefineKernel] Failed for {kernel_name}: {e}")
            import traceback
            traceback.print_exc()

    return on_define_kernel
