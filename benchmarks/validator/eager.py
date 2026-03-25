"""Eager interpreter execution, buffer value extraction, and deferred eager.

All functions in this module are pure / stateless — they operate on
``GraphContext`` and ``CompileSession`` data structures without accessing
any global mutable state.
"""

from __future__ import annotations

import torch
import torch.fx as fx
from typing import Any

from .schema import GraphContext, CompileSession, CaptureRecord
from ._utils import dbg, is_debug


# ------------------------------------------------------------------
# Eager interpreter
# ------------------------------------------------------------------

def run_eager_interpreter(g_ctx: GraphContext):
    """Run the full FX graph eagerly via ``fx.Interpreter``, storing all
    node values in ``g_ctx._eager_env``.

    Stores placeholder values in two separate dicts:

    * ``_primals_input_values``: pre-mutation originals, used for
      input replacement during kernel re-execution.

    * ``buffer_values``: post-mutation values (after copy\_ nodes),
      used as eager *output references* for comparison.
    """
    gm = g_ctx.graph_module
    real_args = g_ctx.real_flat_args
    if gm is None or real_args is None:
        return

    cloned = [
        a.detach().clone() if isinstance(a, torch.Tensor) else a
        for a in real_args
    ]

    placeholder_idx = 0
    for node in gm.graph.nodes:
        if node.op == "placeholder":
            if placeholder_idx < len(cloned):
                val = cloned[placeholder_idx]
                if isinstance(val, torch.Tensor):
                    g_ctx._buffer_orig_strides[node.name] = tuple(val.stride())
                    g_ctx._primals_input_values[node.name] = val.detach().clone()
                    dbg(f"[EagerVal] {node.name} → primals_input (pre-interp)")
            placeholder_idx += 1

    try:
        interp = fx.Interpreter(gm, garbage_collect_values=False)
        with torch.no_grad():
            interp_result = interp.run(*cloned)
        g_ctx._eager_env = dict(interp.env)

        eager_outs = _flatten_eager_outputs(interp_result)
        if eager_outs:
            g_ctx._eager_outputs = [
                t.detach().clone() if isinstance(t, torch.Tensor) else t
                for t in eager_outs
            ]
            dbg(f"[EagerInterp] graph {g_ctx.graph_id}: saved {len(eager_outs)} eager outputs")

        for node in gm.graph.nodes:
            if node.op == "placeholder":
                val = g_ctx._eager_env.get(node)
                if isinstance(val, torch.Tensor):
                    g_ctx.buffer_values[node.name] = val.detach().clone()
                    dbg(f"[EagerVal] {node.name} → placeholder (post-interp)")

        dbg(
            f"[EagerInterp] graph {g_ctx.graph_id}: "
            f"env has {len(g_ctx._eager_env)} entries, "
            f"{len(g_ctx.buffer_values)} buffer values (incl. primals)"
        )
    except Exception as e:
        print(f"[EagerInterp] Failed on graph {g_ctx.graph_id}: {e}")
        g_ctx._eager_env = None


# ------------------------------------------------------------------
# Buffer value helpers
# ------------------------------------------------------------------

def store_buffer_value(g_ctx: GraphContext, buf_name: str, val: torch.Tensor):
    """Store a buffer's eager value, preserving original stride metadata."""
    g_ctx._buffer_orig_strides[buf_name] = tuple(val.stride())
    g_ctx.buffer_values[buf_name] = val.detach().clone()


def match_shape(src: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Reshape *src* to match *target*'s shape, preserving strides if possible."""
    if src.shape == target.shape:
        return src
    return src.reshape(target.shape)


def extract_buffer_eager_value(g_ctx: GraphContext, buf_name: str):
    """Look up the eager value for a buffer from ``_eager_env`` via
    ``buffer_to_value_spec`` and store it in ``buffer_values``.

    When ``buffer_to_value_spec`` has no entry for *buf_name* but
    ``buffer_to_fx_node`` does, the buffer might be an internal
    intermediate of a decomposed FX node.  In that case the FX node's
    eager value does NOT match the buffer's actual content, so we skip
    the extraction rather than store a wrong value.
    """
    eager_env = g_ctx._eager_env
    if eager_env is None:
        return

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

            has_sibling_in_spec = any(
                n is fx_node
                for n, _ in g_ctx.buffer_to_value_spec.values()
            )
            if has_sibling_in_spec:
                dbg(
                    f"[EagerVal] {buf_name} → SKIP: sibling in spec "
                    f"for decomposed node {fx_node.name}"
                )
                return

            val = eager_env.get(fx_node)
            if isinstance(val, torch.Tensor):
                g_ctx._buffer_orig_strides[buf_name] = tuple(val.stride())
                g_ctx.buffer_values[buf_name] = val.detach().clone()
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
        g_ctx._buffer_orig_strides[buf_name] = tuple(val.stride())
        g_ctx.buffer_values[buf_name] = val.detach().clone()
        dbg(f"[EagerVal] {buf_name} → {node.name} path={path}")


# ------------------------------------------------------------------
# Deferred eager execution
# ------------------------------------------------------------------

def run_deferred_eager(compile_session: CompileSession | None, cpu_offload: bool):
    """Run eager interpreters for all graphs that have not been evaluated yet.

    Called from ``validate_captures`` AFTER model execution is complete, so
    GPU memory consumed by the model can be released first.
    """
    if compile_session is None:
        return

    for g_ctx in compile_session.graphs:
        if g_ctx._saved_call_args is not None:
            g_ctx.real_flat_args = g_ctx._saved_call_args
            g_ctx._saved_call_args = None
            g_ctx._reset_eager_state()

        if g_ctx.buffer_values:
            continue

        if g_ctx.real_flat_args is None:
            dbg(f"[DeferredEager] graph {g_ctx.graph_id}: no args available, skipping")
            continue

        if cpu_offload:
            target_device = infer_device(g_ctx)
            if target_device is not None:
                g_ctx.real_flat_args = [
                    a.to(target_device) if isinstance(a, torch.Tensor) else a
                    for a in g_ctx.real_flat_args
                ]

        dbg(
            f"[DeferredEager] graph {g_ctx.graph_id} ({g_ctx.graph_type}): "
            f"running eager interpreter with {len(g_ctx.real_flat_args)} args"
        )

        run_eager_interpreter(g_ctx)

        if g_ctx._eager_env is not None:
            for buf_name in list(g_ctx.buffer_to_fx_node.keys()):
                if buf_name not in g_ctx.buffer_values:
                    extract_buffer_eager_value(g_ctx, buf_name)

            dbg(
                f"[DeferredEager] graph {g_ctx.graph_id}: "
                f"extracted {len(g_ctx.buffer_values)} buffer values"
            )

            g_ctx._eager_env = None

            if cpu_offload:
                _offload_eager_results(g_ctx)
                g_ctx.real_flat_args = None
                dbg(
                    f"[DeferredEager] graph {g_ctx.graph_id}: "
                    f"offloaded {len(g_ctx.buffer_values)} buffer values to CPU"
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


def _offload_eager_results(g_ctx: GraphContext):
    """Move all eager reference values from accelerator to CPU."""
    for buf_name in list(g_ctx.buffer_values.keys()):
        val = g_ctx.buffer_values[buf_name]
        if isinstance(val, torch.Tensor) and val.device.type != "cpu":
            g_ctx.buffer_values[buf_name] = val.to("cpu")
    for buf_name in list(g_ctx._primals_input_values.keys()):
        val = g_ctx._primals_input_values[buf_name]
        if isinstance(val, torch.Tensor) and val.device.type != "cpu":
            g_ctx._primals_input_values[buf_name] = val.to("cpu")
    if g_ctx._eager_outputs:
        g_ctx._eager_outputs = [
            t.to("cpu") if isinstance(t, torch.Tensor) else t
            for t in g_ctx._eager_outputs
        ]


def migrate_capture_to_cpu(capture: CaptureRecord):
    """Move capture tensors back to CPU after validation (reverse of migrate_capture_to_device)."""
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
