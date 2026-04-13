"""Kernel-level matching, re-execution, and precision comparison.

Validation is performed **per invocation**: each ``InvocationRecord``
carries its own captures and its own eager reference values, so there
is no cross-step contamination.
"""

from __future__ import annotations

import torch
from typing import Any, Callable
from collections import defaultdict, deque

from .schema import (
    GraphContext, InvocationRecord, KernelInfo,
    ComparisonResult, CaptureRecord,
    InputComparisonResult, KernelReport, GraphComparisonResult,
)
from .comparator import TensorComparator
from .eager import migrate_capture_to_device, migrate_capture_to_cpu, debug_input_similarity
from ._utils import dbg, env_flag


# ------------------------------------------------------------------
# Helper: resolve fx node name for a buffer
# ------------------------------------------------------------------

def _resolve_fx_node_name(g_ctx: GraphContext | None, buf_name: str | None) -> str | None:
    if g_ctx is None or buf_name is None:
        return None
    fx_node = g_ctx.buffer_to_fx_node.get(buf_name)
    if fx_node is not None and hasattr(fx_node, "name"):
        return fx_node.name
    return None


# ------------------------------------------------------------------
# Per-invocation matching & orchestration
# ------------------------------------------------------------------

def match_and_validate_invocation(
    g_ctx: GraphContext,
    inv: InvocationRecord,
    captor: Any,
    comparator: TensorComparator,
    cpu_offload: bool,
) -> list[KernelReport]:
    """Match captures in *inv* against compile-time kernels in *g_ctx*,
    then validate each matched pair.

    Each invocation gets a fresh kernel queue so there is no cross-
    invocation state leakage.
    """
    kernel_queues: dict[str, deque[KernelInfo]] = defaultdict(deque)
    for kernel in g_ctx.kernels:
        name = kernel.kernel_name or ""
        kernel_queues[name].append(kernel)

    kernel_reports: list[KernelReport] = []
    matched_count = 0
    unmatched_captures: list[CaptureRecord] = []

    for capture in inv.captures:
        name = capture.kernel_name
        queue = kernel_queues.get(name)

        if queue:
            kernel = queue.popleft()
            matched_count += 1
            dbg(
                f"[Match] graph {g_ctx.graph_id} inv {inv.invocation_idx} "
                f"capture '{name}' → {kernel.kernel_id} "
                f"(in={len(capture.input_tensors)}, out={len(capture.output_tensors)})"
            )

            kr = validate_kernel(
                kernel, capture, g_ctx, inv, captor, comparator, cpu_offload
            )
            kr._capture = capture
            kr._kernel_info = kernel
            kr._invocation = inv
            kernel_reports.append(kr)
        else:
            unmatched_captures.append(capture)

    if unmatched_captures:
        dbg(
            f"[Match] graph {g_ctx.graph_id} inv {inv.invocation_idx}: "
            f"{len(unmatched_captures)} captures unmatched"
        )

    unmatched_kernels = [k for q in kernel_queues.values() for k in q]

    print(
        f"[Validator] Graph {g_ctx.graph_id} inv {inv.invocation_idx}: "
        f"matched {matched_count}/{len(inv.captures)} captures "
        f"to {matched_count}/{len(g_ctx.kernels)} KernelInfos"
    )
    if unmatched_captures:
        print(f"  {len(unmatched_captures)} captures unmatched (template/extern kernels)")
    if unmatched_kernels:
        print(f"  {len(unmatched_kernels)} KernelInfos never executed")

    return kernel_reports


# ------------------------------------------------------------------
# Single-kernel validation
# ------------------------------------------------------------------

def _compare_only_kernel_io_enabled() -> bool:
    return env_flag("VALIDATOR_COMPARE_ONLY_KERNEL_IO", default=False)


def validate_kernel(
    kernel: KernelInfo,
    capture: CaptureRecord,
    g_ctx: GraphContext,
    inv: InvocationRecord,
    captor: Any,
    comparator: TensorComparator,
    cpu_offload: bool,
) -> KernelReport:
    """Validate a single kernel via input replacement + re-execution."""
    kernel_name = kernel.kernel_name or ""
    graph_type = kernel.graph_type
    output_results: list[ComparisonResult] = []
    input_cmps: list[InputComparisonResult] = []

    def _make_skip_report(reason: str) -> KernelReport:
        skip_cmp = ComparisonResult(
            kernel_id=kernel.kernel_id, output_idx=0,
            ref_provider="eager_buffer", status="SKIP",
            kernel_name=kernel_name, graph_type=graph_type,
            reason=reason,
        )
        return KernelReport(
            kernel_id=kernel.kernel_id,
            kernel_name=kernel_name,
            graph_type=graph_type,
            in_bufs=list(kernel._input_buffer_names),
            out_bufs=list(kernel._output_buffer_names),
            output_comparisons=[skip_cmp],
            status="SKIP",
        )

    if not inv.buffer_values:
        return _make_skip_report("no buffer values available")

    arg_to_buffer = kernel._arg_to_buffer
    if not arg_to_buffer:
        return _make_skip_report("no arg_to_buffer mapping")

    if not kernel._input_buffer_names:
        return _make_skip_report("initialization kernel (no input buffers)")

    if cpu_offload:
        migrate_capture_to_device(capture, g_ctx)

    warning: str | None = None

    compare_only_mode = _compare_only_kernel_io_enabled()
    if compare_only_mode:
        input_cmps, unreplaced_bufs = compare_kernel_inputs_only(
            kernel, capture, inv
        )
        output_results.extend(
            direct_compare(kernel, capture, inv, comparator)
        )
        if unreplaced_bufs:
            warning = (
                f"compare-only mode: buffers {unreplaced_bufs} have no eager ref; "
                f"input comparison kept runtime values."
            )
        else:
            warning = (
                "compare-only mode enabled via VALIDATOR_COMPARE_ONLY_KERNEL_IO=1: "
                "kernel re-execution skipped; outputs are compared directly against "
                "capture runtime tensors"
            )
    else:
        reexec_result = reexecute_with_eager_inputs(
            kernel, capture, g_ctx, inv, captor
        )

        if reexec_result is not None:
            reexec_outputs, unreplaced_bufs, inout_output_bufs, input_cmps = reexec_result

            if unreplaced_bufs:
                warning = (
                    f"partial input replacement: buffers {unreplaced_bufs} "
                    f"kept runtime values (upstream error may propagate)"
                )

            for buf_name, reexec_tensor in reexec_outputs.items():
                if (
                    buf_name in inout_output_bufs
                    and "embedding_dense_backward" in (kernel_name or "")
                ):
                    output_results.append(ComparisonResult(
                        kernel_id=kernel.kernel_id,
                        output_idx=len(output_results),
                        ref_provider="eager_buffer",
                        status="SKIP",
                        kernel_name=kernel_name,
                        graph_type=graph_type,
                        reason=(
                            "skip in_out output for embedding_dense_backward-style "
                            "kernel (stateful in-place accumulation is not replay-stable)"
                        ),
                    ))
                    continue

                ref = inv.buffer_values.get(buf_name)
                if ref is None:
                    output_results.append(ComparisonResult(
                        kernel_id=kernel.kernel_id,
                        output_idx=len(output_results),
                        ref_provider="eager_buffer", status="SKIP",
                        kernel_name=kernel_name, graph_type=graph_type,
                        reason=f"no eager ref for output buffer {buf_name}",
                    ))
                    continue

                actual = reexec_tensor
                orig_strides = inv._buffer_orig_strides.get(buf_name)
                dbg(
                    f"[OutputCmp] {kernel.kernel_id} {buf_name}: "
                    f"actual shape={list(actual.shape)} stride={list(actual.stride())} "
                    f"ref shape={list(ref.shape)} stride={list(ref.stride())} "
                    f"orig_strides={orig_strides}"
                )
                if ref.numel() != actual.numel():
                    output_results.append(ComparisonResult(
                        kernel_id=kernel.kernel_id,
                        output_idx=len(output_results),
                        ref_provider="eager_buffer", status="SKIP",
                        kernel_name=kernel_name, graph_type=graph_type,
                        reason=f"numel mismatch: ref={ref.numel()} actual={actual.numel()}",
                    ))
                    continue

                if ref.shape != actual.shape:
                    if ref.numel() == actual.numel():
                        matched = torch.empty_strided(
                            ref.shape, ref.stride(),
                            dtype=actual.dtype, device=actual.device,
                        )
                        matched.as_strided([matched.numel()], [1]).copy_(
                            actual.as_strided([actual.numel()], [1])
                        )
                        actual = matched

                cmp = comparator.compare(
                    ref, actual,
                    kernel.kernel_id, len(output_results),
                    ref_provider="eager_buffer",
                    kernel_name=kernel_name,
                )
                cmp.graph_type = graph_type
                output_results.append(cmp)
        else:
            output_results.extend(
                direct_compare(kernel, capture, inv, comparator)
            )

    if not output_results:
        output_results.append(ComparisonResult(
            kernel_id=kernel.kernel_id, output_idx=0,
            ref_provider="eager_buffer", status="SKIP",
            kernel_name=kernel_name, graph_type=graph_type,
            reason="no output buffers to compare",
        ))

    overall = _derive_kernel_status(output_results)

    if cpu_offload:
        migrate_capture_to_cpu(capture)

    return KernelReport(
        kernel_id=kernel.kernel_id,
        kernel_name=kernel_name,
        graph_type=graph_type,
        in_bufs=list(kernel._input_buffer_names),
        out_bufs=list(kernel._output_buffer_names),
        input_comparisons=input_cmps,
        output_comparisons=output_results,
        warning=warning,
        status=overall,
    )


def compare_kernel_inputs_only(
    kernel: KernelInfo,
    capture: CaptureRecord,
    inv: InvocationRecord,
) -> tuple[list[InputComparisonResult], list[str]]:
    """Compare runtime kernel inputs against eager references without replay."""
    if (
        capture._raw_args is None
        or capture.input_indices is None
        or capture.input_arg_names is None
    ):
        return [], []

    arg_to_buffer = kernel._arg_to_buffer
    inplace_input_map = kernel._inplace_input_map
    buffer_values = inv.buffer_values
    primals_input = inv._primals_input_values

    input_comparisons: list[InputComparisonResult] = []
    unreplaced_bufs: list[str] = []

    for j, arg_name in enumerate(capture.input_arg_names):
        input_buf = inplace_input_map.get(arg_name)
        buf_name = input_buf if input_buf is not None else arg_to_buffer.get(arg_name)

        idx = capture.input_indices[j]
        raw_arg = capture._raw_args[idx]
        if not isinstance(raw_arg, torch.Tensor):
            continue

        if buf_name is not None and buf_name in primals_input:
            effective_values = primals_input
        else:
            effective_values = buffer_values

        runtime_t = (
            capture.input_tensors[j] if j < len(capture.input_tensors)
            else raw_arg
        )

        fx_name = _resolve_fx_node_name(None, buf_name)

        if buf_name is None or buf_name not in effective_values:
            unreplaced_bufs.append(buf_name or f"?({arg_name})")
            input_comparisons.append(InputComparisonResult(
                arg_name=arg_name,
                buf_name=buf_name,
                fx_node_name=fx_name,
                shape=list(runtime_t.shape),
                stride=list(runtime_t.stride()),
                dtype=str(runtime_t.dtype),
                status="kept_runtime",
            ))
            continue

        eager_t = effective_values[buf_name]
        if eager_t.dtype != runtime_t.dtype or eager_t.numel() != runtime_t.numel():
            unreplaced_bufs.append(buf_name or f"?({arg_name})")
            input_comparisons.append(InputComparisonResult(
                arg_name=arg_name,
                buf_name=buf_name,
                fx_node_name=fx_name,
                shape=list(runtime_t.shape),
                stride=list(runtime_t.stride()),
                dtype=str(runtime_t.dtype),
                eager_shape=list(eager_t.shape),
                eager_stride=list(eager_t.stride()),
                status="kept_runtime",
            ))
            continue

        if eager_t.shape != runtime_t.shape:
            target = torch.empty_strided(
                runtime_t.size(), runtime_t.stride(),
                dtype=runtime_t.dtype, device=runtime_t.device,
            )
            target.as_strided([target.numel()], [1]).copy_(
                eager_t.as_strided([eager_t.numel()], [1])
            )
        else:
            target = torch.empty_strided(
                runtime_t.size(), runtime_t.stride(),
                dtype=runtime_t.dtype, device=runtime_t.device,
            )
            target.copy_(eager_t)

        icmp = _compute_input_comparison(
            arg_name, buf_name, runtime_t, target,
            fx_node_name=fx_name,
        )
        input_comparisons.append(icmp)
        debug_input_similarity(
            kernel.kernel_id, arg_name, buf_name, runtime_t, target
        )

    return input_comparisons, unreplaced_bufs


def _derive_kernel_status(results: list[ComparisonResult]) -> str:
    if any(r.status == "FAIL" for r in results):
        return "FAIL"
    if any(r.status == "ERROR" for r in results):
        return "ERROR"
    if all(r.status == "SKIP" for r in results):
        return "SKIP"
    return "PASS"


# ------------------------------------------------------------------
# Re-execution with eager inputs
# ------------------------------------------------------------------

def reexecute_with_eager_inputs(
    kernel: KernelInfo,
    capture: CaptureRecord,
    g_ctx: GraphContext,
    inv: InvocationRecord,
    captor: Any,
) -> tuple[dict[str, torch.Tensor], list[str], set[str], list[InputComparisonResult]] | None:
    """Re-execute a kernel with eager reference values as inputs.

    Returns ``(output_dict, unreplaced_bufs, inout_output_bufs, input_comparisons)``
    on success, or ``None`` if re-execution infrastructure is unavailable.
    """
    if (
        capture._raw_args is None
        or capture.input_indices is None
        or capture.output_indices is None
        or capture.input_arg_names is None
        or captor is None
        or captor._original_run_fn is None
    ):
        dbg(f"[ReExec] {kernel.kernel_id}: missing capture data, skipping")
        return None

    arg_to_buffer = kernel._arg_to_buffer
    inplace_input_map = kernel._inplace_input_map
    buffer_values = inv.buffer_values
    primals_input = inv._primals_input_values

    def _storage_key(t: torch.Tensor) -> tuple | None:
        try:
            st = t.untyped_storage()
            return (str(t.device), st.data_ptr(), t.dtype)
        except Exception:
            return None

    def _collect_alias_groups(raw_args: tuple, candidate_indices: set[int]) -> list[list[int]]:
        groups: dict[tuple, list[int]] = {}
        for idx in sorted(candidate_indices):
            if idx >= len(raw_args):
                continue
            arg = raw_args[idx]
            if not isinstance(arg, torch.Tensor):
                continue
            key = _storage_key(arg)
            if key is None:
                continue
            groups.setdefault(key, []).append(idx)
        return [g for g in groups.values() if len(g) > 1]

    def _make_alias_view(
        shared_base: torch.Tensor,
        raw_template: torch.Tensor,
    ) -> torch.Tensor:
        return shared_base.as_strided(
            raw_template.size(),
            raw_template.stride(),
            raw_template.storage_offset(),
        )

    def _apply_storage_aliases(
        new_args: list,
        raw_args: tuple,
        candidate_indices: set[int],
        idx_to_name: dict[int, str],
    ) -> None:
        alias_groups = _collect_alias_groups(raw_args, candidate_indices)
        for group in alias_groups:
            typed_group = [
                i for i in group
                if i < len(raw_args) and isinstance(raw_args[i], torch.Tensor)
            ]
            if not typed_group:
                continue
            exemplar: torch.Tensor = raw_args[typed_group[0]]
            storage_elems = exemplar.untyped_storage().nbytes() // exemplar.element_size()
            shared_base = torch.empty(
                storage_elems,
                dtype=exemplar.dtype,
                device=exemplar.device,
            )

            for idx in typed_group:
                raw_t = raw_args[idx]
                view = _make_alias_view(shared_base, raw_t)
                view.copy_(raw_t)

            canonical_idx = None
            for idx in typed_group:
                name = idx_to_name.get(idx, "")
                if isinstance(name, str) and name.startswith("in_out_ptr"):
                    canonical_idx = idx
                    break
            if canonical_idx is None:
                canonical_idx = typed_group[0]

            raw_canonical = raw_args[canonical_idx]
            canonical_view = _make_alias_view(shared_base, raw_canonical)
            src = (
                new_args[canonical_idx]
                if isinstance(new_args[canonical_idx], torch.Tensor)
                else raw_canonical
            )
            if src.dtype == canonical_view.dtype and src.numel() == canonical_view.numel():
                if src.shape != canonical_view.shape or src.stride() != canonical_view.stride():
                    adapted = torch.empty_strided(
                        canonical_view.size(),
                        canonical_view.stride(),
                        dtype=canonical_view.dtype,
                        device=canonical_view.device,
                    )
                    adapted.as_strided([adapted.numel()], [1]).copy_(
                        src.as_strided([src.numel()], [1])
                    )
                    src = adapted
                canonical_view.copy_(src)

            for idx in typed_group:
                raw_t = raw_args[idx]
                view = _make_alias_view(shared_base, raw_t)
                new_args[idx] = view

            dbg(
                f"[ReExec] {kernel.kernel_id}: preserved storage alias "
                f"indices {typed_group}, canonical={canonical_idx}"
            )

    try:
        new_args = list(capture._raw_args)
        unreplaced_bufs: list[str] = []
        input_comparisons: list[InputComparisonResult] = []

        for j, arg_name in enumerate(capture.input_arg_names):
            input_buf = inplace_input_map.get(arg_name)
            buf_name = input_buf if input_buf is not None else arg_to_buffer.get(arg_name)

            idx = capture.input_indices[j]
            raw_arg = capture._raw_args[idx]

            if not isinstance(raw_arg, torch.Tensor):
                continue

            if buf_name is not None and buf_name in primals_input:
                effective_values = primals_input
            else:
                effective_values = buffer_values

            fx_name = _resolve_fx_node_name(g_ctx, buf_name)

            if buf_name is None or buf_name not in effective_values:
                unreplaced_bufs.append(buf_name or f"?({arg_name})")
                dbg(
                    f"[ReExec] {kernel.kernel_id}: input {arg_name} "
                    f"→ buf={buf_name}, no eager ref, keeping runtime value"
                )
                input_comparisons.append(InputComparisonResult(
                    arg_name=arg_name,
                    buf_name=buf_name,
                    fx_node_name=fx_name,
                    shape=list(raw_arg.shape),
                    stride=list(raw_arg.stride()),
                    dtype=str(raw_arg.dtype),
                    status="kept_runtime",
                ))
                if j < len(capture.input_tensors):
                    new_args[idx] = capture.input_tensors[j].clone()
                else:
                    new_args[idx] = raw_arg.clone()
                continue

            eager_t = effective_values[buf_name]

            if eager_t.dtype != raw_arg.dtype:
                unreplaced_bufs.append(buf_name)
                dbg(
                    f"[ReExec] {kernel.kernel_id}: input {arg_name} "
                    f"dtype mismatch eager={eager_t.dtype} raw={raw_arg.dtype}, keeping runtime"
                )
                input_comparisons.append(InputComparisonResult(
                    arg_name=arg_name,
                    buf_name=buf_name,
                    fx_node_name=fx_name,
                    shape=list(raw_arg.shape),
                    stride=list(raw_arg.stride()),
                    dtype=str(raw_arg.dtype),
                    eager_shape=list(eager_t.shape),
                    eager_stride=list(eager_t.stride()),
                    status="kept_runtime",
                ))
                new_args[idx] = raw_arg.clone()
                continue

            if eager_t.numel() != raw_arg.numel():
                unreplaced_bufs.append(buf_name)
                dbg(
                    f"[ReExec] {kernel.kernel_id}: input {arg_name} "
                    f"numel mismatch eager={eager_t.numel()} raw={raw_arg.numel()}, keeping runtime"
                )
                input_comparisons.append(InputComparisonResult(
                    arg_name=arg_name,
                    buf_name=buf_name,
                    fx_node_name=fx_name,
                    shape=list(raw_arg.shape),
                    stride=list(raw_arg.stride()),
                    dtype=str(raw_arg.dtype),
                    eager_shape=list(eager_t.shape),
                    eager_stride=list(eager_t.stride()),
                    status="kept_runtime",
                ))
                new_args[idx] = raw_arg.clone()
                continue

            src = eager_t
            if src.shape != raw_arg.shape:
                dbg(
                    f"[ReExec] {kernel.kernel_id}: {arg_name} "
                    f"shape mismatch eager={list(src.shape)} "
                    f"raw={list(raw_arg.shape)} stride={list(raw_arg.stride())}"
                )
                target = torch.empty_strided(
                    raw_arg.size(), raw_arg.stride(),
                    dtype=raw_arg.dtype, device=raw_arg.device,
                )
                target.as_strided([target.numel()], [1]).copy_(
                    src.as_strided([src.numel()], [1])
                )
            else:
                target = torch.empty_strided(
                    raw_arg.size(), raw_arg.stride(),
                    dtype=raw_arg.dtype, device=raw_arg.device,
                )
                target.copy_(src)

            runtime_t = (
                capture.input_tensors[j] if j < len(capture.input_tensors)
                else raw_arg
            )
            icmp = _compute_input_comparison(
                arg_name, buf_name, runtime_t, target,
                fx_node_name=fx_name,
            )
            input_comparisons.append(icmp)

            debug_input_similarity(
                kernel.kernel_id, arg_name, buf_name,
                runtime_t, target,
            )
            new_args[idx] = target

        input_idx_set = set(capture.input_indices)
        for k, out_idx in enumerate(capture.output_indices):
            if out_idx not in input_idx_set:
                raw_out = capture._raw_args[out_idx]
                if isinstance(raw_out, torch.Tensor):
                    dbg(
                        f"[ReExec] {kernel.kernel_id}: output buf idx={out_idx} "
                        f"shape={list(raw_out.shape)} stride={list(raw_out.stride())}"
                    )
                    out_buf = torch.empty_strided(
                        raw_out.size(), raw_out.stride(),
                        dtype=raw_out.dtype, device=raw_out.device,
                    )
                    out_buf.zero_()
                    new_args[out_idx] = out_buf

        idx_to_name = build_idx_to_arg_name(capture)
        pointer_arg_indices = set(idx_to_name.keys())
        _apply_storage_aliases(new_args, capture._raw_args, pointer_arg_indices, idx_to_name)

        reexec_kwargs = capture._raw_kwargs or {}
        with torch.no_grad():
            captor._original_run_fn(
                capture.autotuner_ref, *new_args, **reexec_kwargs
            )

        result: dict[str, torch.Tensor] = {}
        inout_output_bufs: set[str] = set()

        for out_idx in capture.output_indices:
            arg_name = idx_to_name.get(out_idx)
            if arg_name:
                buf_name = arg_to_buffer.get(arg_name)
                if buf_name:
                    result[buf_name] = new_args[out_idx].detach().clone()
                    if isinstance(arg_name, str) and arg_name.startswith("in_out_ptr"):
                        inout_output_bufs.add(buf_name)

        if not result:
            return None

        if unreplaced_bufs:
            dbg(
                f"[ReExec] {kernel.kernel_id}: partial replacement, "
                f"unreplaced={unreplaced_bufs}"
            )

        return result, unreplaced_bufs, inout_output_bufs, input_comparisons

    except Exception as e:
        dbg(f"[ReExec] {kernel.kernel_id}: failed: {e}")
        return None


# ------------------------------------------------------------------
# Input comparison helper
# ------------------------------------------------------------------

def _compute_input_comparison(
    arg_name: str,
    buf_name: str | None,
    runtime_input: torch.Tensor,
    eager_replacement: torch.Tensor,
    fx_node_name: str | None = None,
) -> InputComparisonResult:
    """Compute comparison metrics between runtime input and eager replacement."""
    try:
        rt = runtime_input.float()
        eg = eager_replacement.float()
        if rt.shape != eg.shape:
            if rt.numel() == eg.numel():
                eg = eg.reshape(rt.shape)
            else:
                return InputComparisonResult(
                    arg_name=arg_name, buf_name=buf_name,
                    fx_node_name=fx_node_name,
                    shape=list(runtime_input.shape),
                    stride=list(runtime_input.stride()),
                    dtype=str(runtime_input.dtype),
                    eager_shape=list(eager_replacement.shape),
                    eager_stride=list(eager_replacement.stride()),
                    status="replaced",
                )
        diff = (rt - eg).abs()
        max_abs = diff.max().item()
        mean_abs = diff.mean().item()
        denom = eg.abs().clamp(min=1e-12)
        max_rel = (diff / denom).max().item()
        return InputComparisonResult(
            arg_name=arg_name, buf_name=buf_name,
            fx_node_name=fx_node_name,
            shape=list(runtime_input.shape),
            stride=list(runtime_input.stride()),
            dtype=str(runtime_input.dtype),
            eager_shape=list(eager_replacement.shape),
            eager_stride=list(eager_replacement.stride()),
            max_abs_diff=max_abs,
            mean_abs_diff=mean_abs,
            max_rel_diff=max_rel,
            status="replaced",
        )
    except Exception:
        return InputComparisonResult(
            arg_name=arg_name, buf_name=buf_name,
            fx_node_name=fx_node_name,
            shape=list(runtime_input.shape),
            stride=list(runtime_input.stride()),
            dtype=str(runtime_input.dtype),
            eager_shape=list(eager_replacement.shape),
            eager_stride=list(eager_replacement.stride()),
            status="replaced",
        )


# ------------------------------------------------------------------
# Direct comparison (fallback)
# ------------------------------------------------------------------

def direct_compare(
    kernel: KernelInfo,
    capture: CaptureRecord,
    inv: InvocationRecord,
    comparator: TensorComparator,
) -> list[ComparisonResult]:
    """Fallback: compare captured outputs directly against eager refs
    (without input replacement). Used when re-execution infra is missing."""
    results: list[ComparisonResult] = []
    kernel_name = kernel.kernel_name or ""
    arg_to_buffer = kernel._arg_to_buffer

    captured_output_by_buf = map_captured_outputs(capture, arg_to_buffer)

    for buf_name in kernel._output_buffer_names:
        ref = inv.buffer_values.get(buf_name)
        actual = captured_output_by_buf.get(buf_name)

        if ref is None or actual is None:
            continue

        if ref.numel() != actual.numel():
            continue

        if ref.shape != actual.shape:
            matched = torch.empty_strided(
                ref.shape, ref.stride(),
                dtype=actual.dtype, device=actual.device,
            )
            matched.as_strided([matched.numel()], [1]).copy_(
                actual.as_strided([actual.numel()], [1])
            )
            actual = matched

        cmp = comparator.compare(
            ref, actual,
            kernel.kernel_id, len(results),
            ref_provider="eager_buffer",
            kernel_name=kernel_name,
        )
        cmp.warning = "no input replacement (re-execution unavailable), upstream errors may propagate"
        results.append(cmp)

    return results


# ------------------------------------------------------------------
# Output mapping helpers
# ------------------------------------------------------------------

def build_idx_to_arg_name(capture: CaptureRecord) -> dict[int, str]:
    """Build runtime_index -> arg_name mapping."""
    if capture.autotuner_ref is None:
        return _build_positional_idx_to_name(capture)

    triton_meta = getattr(capture.autotuner_ref, "triton_meta", None)
    if not triton_meta or "signature" not in triton_meta:
        return _build_positional_idx_to_name(capture)

    fn = getattr(capture.autotuner_ref, "fn", None)
    arg_names_list: list[str] | None = getattr(fn, "arg_names", None) if fn else None

    sig = triton_meta["signature"]
    result: dict[int, str] = {}
    runtime_idx = 0
    for param_key, param_type in sig.items():
        if param_type == "constexpr":
            continue
        if isinstance(param_key, str):
            pname = param_key
        elif arg_names_list and isinstance(param_key, int) and param_key < len(arg_names_list):
            pname = arg_names_list[param_key]
        else:
            pname = str(param_key)
        result[runtime_idx] = pname
        runtime_idx += 1
    return result


def _build_positional_idx_to_name(capture: CaptureRecord) -> dict[int, str]:
    """Fallback for non-Triton backends: map every known index to ``arg_N``."""
    result: dict[int, str] = {}
    all_indices: set[int] = set()
    if capture.input_indices:
        all_indices.update(capture.input_indices)
    if capture.output_indices:
        all_indices.update(capture.output_indices)
    if capture.input_arg_names and capture.input_indices:
        for idx, name in zip(capture.input_indices, capture.input_arg_names):
            result[idx] = name
    for idx in all_indices:
        if idx not in result:
            result[idx] = f"arg_{idx}"
    return result


def map_captured_outputs(
    capture: CaptureRecord, arg_to_buffer: dict[str, str]
) -> dict[str, torch.Tensor]:
    """Map captured output tensors to buffer names."""
    result: dict[str, torch.Tensor] = {}
    if capture.output_indices is None or capture.autotuner_ref is None:
        return result

    idx_to_name = build_idx_to_arg_name(capture)
    for k, out_idx in enumerate(capture.output_indices):
        arg_name = idx_to_name.get(out_idx)
        if arg_name and k < len(capture.output_tensors):
            buf_name = arg_to_buffer.get(arg_name)
            if buf_name:
                result[buf_name] = capture.output_tensors[k]
    return result


# ------------------------------------------------------------------
# Graph-level comparison (per invocation)
# ------------------------------------------------------------------

def compare_graph_outputs(
    inv: InvocationRecord,
    comparator: TensorComparator,
) -> GraphComparisonResult:
    """Compare compiled graph outputs against eager interpreter outputs
    for a single invocation."""
    graph_id = inv.graph_id
    label = f"graph_{graph_id}_inv_{inv.invocation_idx}"

    compiled_inputs = inv.call_args
    eager_inputs = inv._eager_inputs

    compiled = inv.compiled_outputs
    eager = inv._eager_outputs

    reason = []
    if compiled_inputs is None:
        reason.append("no compiled graph inputs")
    if eager_inputs is None:
        reason.append("no eager graph inputs")
    if compiled is None:
        reason.append("no compiled outputs")
    if eager is None:
        reason.append("no eager outputs")
    if reason:
        return GraphComparisonResult(
            graph_id=graph_id,
            graph_type="",
            status="SKIP",
            error="; ".join(reason),
        )

    input_cmps = _compare_graph_tensor_args(
        eager_args=eager_inputs,
        compiled_args=compiled_inputs,
        comparator=comparator,
        graph_id=graph_id,
        ref_provider="eager_graph_input",
    )

    compiled_tensors = [t for t in compiled if isinstance(t, torch.Tensor)]
    eager_tensors = [t for t in eager if isinstance(t, torch.Tensor)]

    if not compiled_tensors or not eager_tensors:
        return GraphComparisonResult(
            graph_id=graph_id,
            graph_type="",
            status="SKIP",
            input_comparisons=input_cmps,
            error="no tensor outputs to compare",
        )

    n = min(len(compiled_tensors), len(eager_tensors))
    output_cmps: list[ComparisonResult] = []

    for i in range(n):
        c_tensor = compiled_tensors[i]
        e_tensor = eager_tensors[i]

        if c_tensor.numel() != e_tensor.numel():
            output_cmps.append(ComparisonResult(
                kernel_id=label, output_idx=i,
                ref_provider="eager_graph", status="SKIP",
                reason=f"numel mismatch: compiled={c_tensor.numel()} eager={e_tensor.numel()}",
            ))
            continue

        if c_tensor.shape != e_tensor.shape and c_tensor.numel() == e_tensor.numel():
            e_tensor = e_tensor.reshape(c_tensor.shape)

        try:
            cmp = comparator.compare(
                e_tensor, c_tensor,
                kernel_id=label,
                output_idx=i,
                ref_provider="eager_graph",
                kernel_name=label,
            )
            output_cmps.append(cmp)
        except Exception as e:
            output_cmps.append(ComparisonResult(
                kernel_id=label, output_idx=i,
                ref_provider="eager_graph", status="ERROR",
                error=str(e),
            ))

    if len(compiled_tensors) != len(eager_tensors):
        dbg(
            f"[GraphCmp] {label}: output count mismatch "
            f"compiled={len(compiled_tensors)} eager={len(eager_tensors)}, "
            f"compared first {n}"
        )

    overall = _derive_graph_status(input_cmps, output_cmps)

    return GraphComparisonResult(
        graph_id=graph_id,
        graph_type="",
        status=overall,
        input_comparisons=input_cmps,
        output_comparisons=output_cmps,
    )


def _compare_graph_tensor_args(
    eager_args: list,
    compiled_args: list,
    comparator: TensorComparator,
    graph_id: int,
    ref_provider: str,
) -> list[ComparisonResult]:
    """Compare tensor inputs fed to eager GraphModule vs compiled GraphModule."""
    results: list[ComparisonResult] = []
    label = f"graph_{graph_id}"
    n = min(len(eager_args), len(compiled_args))

    for idx in range(n):
        eager_arg = eager_args[idx]
        compiled_arg = compiled_args[idx]

        eager_is_tensor = isinstance(eager_arg, torch.Tensor)
        compiled_is_tensor = isinstance(compiled_arg, torch.Tensor)

        if not eager_is_tensor and not compiled_is_tensor:
            continue

        if eager_is_tensor != compiled_is_tensor:
            results.append(ComparisonResult(
                kernel_id=label,
                output_idx=idx,
                ref_provider=ref_provider,
                status="SKIP",
                kernel_name=label,
                reason=(
                    "input kind mismatch: "
                    f"eager={'tensor' if eager_is_tensor else type(eager_arg).__name__}, "
                    f"compiled={'tensor' if compiled_is_tensor else type(compiled_arg).__name__}"
                ),
            ))
            continue

        if eager_arg.numel() != compiled_arg.numel():
            results.append(ComparisonResult(
                kernel_id=label,
                output_idx=idx,
                ref_provider=ref_provider,
                status="SKIP",
                kernel_name=label,
                reason=f"input numel mismatch: compiled={compiled_arg.numel()} eager={eager_arg.numel()}",
            ))
            continue

        eager_tensor = eager_arg
        if compiled_arg.shape != eager_arg.shape and compiled_arg.numel() == eager_arg.numel():
            eager_tensor = eager_arg.reshape(compiled_arg.shape)

        try:
            cmp = comparator.compare(
                eager_tensor,
                compiled_arg,
                kernel_id=label,
                output_idx=idx,
                ref_provider=ref_provider,
                kernel_name=label,
            )
            results.append(cmp)
        except Exception as e:
            results.append(ComparisonResult(
                kernel_id=label,
                output_idx=idx,
                ref_provider=ref_provider,
                status="ERROR",
                kernel_name=label,
                error=str(e),
            ))

    return results


def _derive_graph_status(
    input_results: list[ComparisonResult],
    output_results: list[ComparisonResult],
) -> str:
    all_results = list(input_results) + list(output_results)
    if not all_results:
        return "SKIP"
    if any(r.status == "FAIL" for r in all_results):
        return "FAIL"
    if any(r.status == "ERROR" for r in all_results):
        return "ERROR"
    if all(r.status == "SKIP" for r in all_results):
        return "SKIP"
    return "PASS"
