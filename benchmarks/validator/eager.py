"""Eager interpreter execution and buffer value extraction.

All functions operate on ``GraphContext`` (compile-time metadata) and
``InvocationRecord`` (per-call runtime data) without accessing global
mutable state.
"""

from __future__ import annotations

import torch
import torch.fx as fx
from typing import Any

from .schema import GraphContext, InvocationRecord, CompileSession, CaptureRecord
from ._utils import dbg, is_debug


# ------------------------------------------------------------------
# Eager interpreter
# ------------------------------------------------------------------

def _snapshot_value_to_cpu(val: Any) -> Any:
    """Detach tensors and move them to CPU recursively."""
    if isinstance(val, torch.Tensor):
        return val.detach().to("cpu")
    if isinstance(val, tuple):
        return tuple(_snapshot_value_to_cpu(v) for v in val)
    if isinstance(val, list):
        return [_snapshot_value_to_cpu(v) for v in val]
    if isinstance(val, dict):
        return {k: _snapshot_value_to_cpu(v) for k, v in val.items()}
    return val


def _collect_tracked_eager_nodes(g_ctx: GraphContext) -> set[fx.Node]:
    """Collect FX nodes whose eager values may be needed after execution."""
    tracked: set[fx.Node] = set()

    gm = g_ctx.graph_module
    if gm is not None:
        for node in gm.graph.nodes:
            if node.op == "placeholder":
                tracked.add(node)

    for node, _ in g_ctx.buffer_to_value_spec.values():
        if isinstance(node, fx.Node):
            tracked.add(node)

    for node in g_ctx.buffer_to_fx_node.values():
        if isinstance(node, fx.Node):
            tracked.add(node)

    return tracked


class _CpuSnapshotInterpreter(fx.Interpreter):
    """Interpreter that snapshots selected node values to CPU as they are produced."""

    def __init__(self, gm, tracked_nodes: set[fx.Node]):
        super().__init__(gm, garbage_collect_values=True)
        self._tracked_nodes = tracked_nodes
        self.snapshots: dict[fx.Node, Any] = {}

    def run_node(self, n: fx.Node) -> Any:
        result = super().run_node(n)
        if n in self._tracked_nodes:
            self.snapshots[n] = _snapshot_value_to_cpu(result)
        return result


# ------------------------------------------------------------------
# Per-invocation eager execution
# ------------------------------------------------------------------

def _run_eager_for_invocation(g_ctx: GraphContext, inv: InvocationRecord, flat_args: list):
    """Run the FX graph eagerly and populate *inv*'s buffer values.

    Stores placeholder values in two separate dicts on the invocation:

    * ``_primals_input_values``: pre-mutation originals (for input replacement).
    * ``buffer_values``: post-mutation values (for output comparison).
    """
    gm = g_ctx.graph_module
    if gm is None:
        return

    cloned = [
        a.detach().clone() if isinstance(a, torch.Tensor) else a
        for a in flat_args
    ]
    inv._eager_inputs = [
        a.detach().to("cpu") if isinstance(a, torch.Tensor) else a
        for a in cloned
    ]

    placeholder_idx = 0
    for node in gm.graph.nodes:
        if node.op == "placeholder":
            if placeholder_idx < len(cloned):
                val = cloned[placeholder_idx]
                if isinstance(val, torch.Tensor):
                    inv._buffer_orig_strides[node.name] = tuple(val.stride())
                    inv._primals_input_values[node.name] = val.detach().to("cpu")
                    dbg(f"[EagerVal] {node.name} → primals_input (pre-interp)")
            placeholder_idx += 1

    try:
        tracked_nodes = _collect_tracked_eager_nodes(g_ctx)
        interp = _CpuSnapshotInterpreter(gm, tracked_nodes)
        with torch.no_grad():
            interp_result = interp.run(*cloned)
        eager_env = dict(interp.snapshots)

        eager_outs = _flatten_eager_outputs(interp_result)
        if eager_outs:
            inv._eager_outputs = [
                t.detach().clone() if isinstance(t, torch.Tensor) else t
                for t in eager_outs
            ]
            dbg(
                f"[EagerInterp] graph {g_ctx.graph_id} inv {inv.invocation_idx}: "
                f"saved {len(eager_outs)} eager outputs"
            )

        for node in gm.graph.nodes:
            if node.op == "placeholder":
                val = eager_env.get(node)
                if isinstance(val, torch.Tensor):
                    inv.buffer_values[node.name] = val.detach().to("cpu")
                    dbg(f"[EagerVal] {node.name} → placeholder (post-interp)")

        for buf_name in list(g_ctx.buffer_to_fx_node.keys()):
            if buf_name not in inv.buffer_values:
                _extract_buffer_eager_value(g_ctx, inv, buf_name, eager_env)

        dbg(
            f"[EagerInterp] graph {g_ctx.graph_id} inv {inv.invocation_idx}: "
            f"env has {len(eager_env)} entries, "
            f"{len(inv.buffer_values)} buffer values (incl. primals)"
        )
    except Exception as e:
        print(
            f"[EagerInterp] Failed on graph {g_ctx.graph_id} "
            f"inv {inv.invocation_idx}: {e}"
        )


def _extract_buffer_eager_value(
    g_ctx: GraphContext,
    inv: InvocationRecord,
    buf_name: str,
    eager_env: dict,
):
    """Look up the eager value for a buffer from *eager_env* via
    ``buffer_to_value_spec`` and store it in *inv*'s buffer_values.
    """
    spec = g_ctx.buffer_to_value_spec.get(buf_name)
    if spec is None:
        fx_node = g_ctx.buffer_to_fx_node.get(buf_name)
        if fx_node is not None:
            mapper = g_ctx._buffer_mapper
            if mapper and buf_name in mapper.internal_intermediates:
                dbg(
                    f"[EagerVal] {buf_name} → SKIP: internal intermediate "
                    f"(not in return value of {fx_node.name})"
                )
                return

            val = eager_env.get(fx_node)
            if isinstance(val, torch.Tensor):
                inv._buffer_orig_strides[buf_name] = tuple(val.stride())
                inv.buffer_values[buf_name] = val.detach().to("cpu")
                dbg(f"[EagerVal] {buf_name} → direct fx_node {fx_node.name}")
        return

    node, path = spec
    val = eager_env.get(node)
    if val is None:
        return

    if path is not None:
        try:
            for idx in path:
                val = val[idx]
        except (IndexError, TypeError, KeyError):
            return

    if isinstance(val, torch.Tensor):
        inv._buffer_orig_strides[buf_name] = tuple(val.stride())
        inv.buffer_values[buf_name] = val.detach().to("cpu")
        dbg(f"[EagerVal] {buf_name} → {node.name} path={path}")


# ------------------------------------------------------------------
# Deferred eager execution
# ------------------------------------------------------------------

def run_deferred_eager(compile_session: CompileSession | None, cpu_offload: bool):
    """Run eager interpreters for every invocation that needs evaluation.

    Each ``InvocationRecord`` with ``call_args`` gets its own eager
    interpreter pass, producing per-invocation ``buffer_values``.
    """
    if compile_session is None:
        return

    for g_ctx in compile_session.graphs:
        if g_ctx.graph_module is None:
            continue

        for inv in g_ctx.invocations:
            if inv.buffer_values:
                continue

            flat_args = inv.call_args
            if flat_args is None:
                flat_args = g_ctx.real_flat_args
            if flat_args is None:
                dbg(
                    f"[DeferredEager] graph {g_ctx.graph_id} "
                    f"inv {inv.invocation_idx}: no args available, skipping"
                )
                continue

            if cpu_offload:
                target_device = infer_device(g_ctx)
                if target_device is not None:
                    flat_args = [
                        a.to(target_device) if isinstance(a, torch.Tensor) else a
                        for a in flat_args
                    ]

            dbg(
                f"[DeferredEager] graph {g_ctx.graph_id} inv {inv.invocation_idx} "
                f"({g_ctx.graph_type}): running eager interpreter "
                f"with {len(flat_args)} args"
            )

            _run_eager_for_invocation(g_ctx, inv, flat_args)

            if cpu_offload:
                _offload_invocation_results(inv)
                inv.call_args = None
                dbg(
                    f"[DeferredEager] graph {g_ctx.graph_id} "
                    f"inv {inv.invocation_idx}: offloaded "
                    f"{len(inv.buffer_values)} buffer values to CPU"
                )


# ------------------------------------------------------------------
# Device inference & capture migration
# ------------------------------------------------------------------

def infer_device(g_ctx: GraphContext):
    """Infer the target device from the graph module's placeholder metadata."""
    if g_ctx.graph_module is None:
        return None
    for node in g_ctx.graph_module.graph.nodes:
        if node.op == "placeholder":
            example = node.meta.get("val")
            if example is None:
                example = node.meta.get("example_value")
            if isinstance(example, torch.Tensor):
                return example.device
    return None


def _offload_invocation_results(inv: InvocationRecord):
    """Move all eager reference values from accelerator to CPU."""
    for buf_name in list(inv.buffer_values.keys()):
        val = inv.buffer_values[buf_name]
        if isinstance(val, torch.Tensor) and val.device.type != "cpu":
            inv.buffer_values[buf_name] = val.to("cpu")
    for buf_name in list(inv._primals_input_values.keys()):
        val = inv._primals_input_values[buf_name]
        if isinstance(val, torch.Tensor) and val.device.type != "cpu":
            inv._primals_input_values[buf_name] = val.to("cpu")
    if inv._eager_outputs:
        inv._eager_outputs = [
            t.to("cpu") if isinstance(t, torch.Tensor) else t
            for t in inv._eager_outputs
        ]


def migrate_capture_to_cpu(capture: CaptureRecord):
    """Move capture tensors back to CPU after validation."""
    if capture._raw_args is not None:
        capture._raw_args = tuple(
            a.to("cpu") if isinstance(a, torch.Tensor) else a
            for a in capture._raw_args
        )
    capture.input_tensors = [
        t.to("cpu") if isinstance(t, torch.Tensor) else t
        for t in capture.input_tensors
    ]
    capture.output_tensors = [
        t.to("cpu") if isinstance(t, torch.Tensor) else t
        for t in capture.output_tensors
    ]


def migrate_capture_to_device(capture: CaptureRecord, g_ctx: GraphContext):
    """Move CPU-offloaded capture tensors back to the compute device."""
    target = infer_device(g_ctx)
    if target is None:
        return
    if capture._raw_args is not None:
        capture._raw_args = tuple(
            a.to(target) if isinstance(a, torch.Tensor) else a
            for a in capture._raw_args
        )
    capture.input_tensors = [
        t.to(target) if isinstance(t, torch.Tensor) else t
        for t in capture.input_tensors
    ]
    capture.output_tensors = [
        t.to(target) if isinstance(t, torch.Tensor) else t
        for t in capture.output_tensors
    ]


# ------------------------------------------------------------------
# Output flattening helper
# ------------------------------------------------------------------

def _flatten_eager_outputs(result) -> list:
    """Flatten FX Interpreter output into a flat list of tensors."""
    if isinstance(result, torch.Tensor):
        return [result]
    if isinstance(result, (list, tuple)):
        flat: list = []
        for item in result:
            if isinstance(item, torch.Tensor):
                flat.append(item)
            elif isinstance(item, (list, tuple)):
                flat.extend(_flatten_eager_outputs(item))
        return flat
    return []


# ------------------------------------------------------------------
# Debug helpers
# ------------------------------------------------------------------

def debug_input_similarity(
    kernel_id: str,
    arg_name: str,
    buf_name: str | None,
    runtime_input: torch.Tensor,
    eager_replacement: torch.Tensor,
):
    """Compare runtime input with eager replacement and print similarity metrics."""
    if not is_debug():
        return
    try:
        rt = runtime_input.float()
        eg = eager_replacement.float()

        if rt.shape != eg.shape:
            if rt.numel() == eg.numel():
                eg = eg.reshape(rt.shape)
            else:
                dbg(
                    f"[InputSim] {kernel_id} {arg_name}({buf_name}): "
                    f"numel mismatch runtime={rt.numel()} eager={eg.numel()}"
                )
                return

        abs_diff = (rt - eg).abs()
        max_abs = abs_diff.max().item()
        mean_abs = abs_diff.mean().item()

        denom = eg.abs().clamp(min=1e-12)
        max_rel = (abs_diff / denom).max().item()

        cos_sim = torch.nn.functional.cosine_similarity(
            rt.flatten().unsqueeze(0),
            eg.flatten().unsqueeze(0),
        ).item()

        allclose = torch.allclose(rt, eg, atol=1e-5, rtol=1e-5)
        status = "MATCH" if allclose else "DIFF"

        dbg(
            f"[InputSim] {kernel_id} {arg_name}({buf_name}): [{status}] "
            f"shape={list(rt.shape)}, "
            f"max_abs_diff={max_abs:.6e}, mean_abs_diff={mean_abs:.6e}, "
            f"max_rel_diff={max_rel:.6e}, cosine_sim={cos_sim:.6f}"
        )
    except Exception as e:
        dbg(f"[InputSim] {kernel_id} {arg_name}({buf_name}): error: {e}")
