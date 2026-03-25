"""Kernel-level matching, re-execution, and precision comparison.

Contains the core validation logic: matching runtime captures to
compile-time KernelInfo objects, re-executing kernels with eager
reference inputs, and comparing outputs.
"""

from __future__ import annotations

import torch
from typing import Any, Callable
from collections import defaultdict, deque

from .schema import (
    CompileSession, GraphContext, KernelInfo,
    ComparisonResult, CaptureRecord,
    InputComparisonResult, KernelReport, GraphComparisonResult
)
from .comparator import TensorComparator
from .eager import migrate_capture_to_device, migrate_capture_to_cpu, debug_input_similarity
from ._utils import dbg


# ------------------------------------------------------------------
# Matching & orchestration
# ------------------------------------------------------------------

def match_and_validate(
    compile_session: CompileSession | None,
    all_kernels: list[KernelInfo],
    captures: list[CaptureRecord],
    captor: Any,
    comparator: TensorComparator,
    cpu_offload: bool,
    find_graph_fn: Callable[[KernelInfo], GraphContext | None],
) -> list[KernelReport]:
    """Match runtime captures to compile-time KernelInfos by kernel_name,
    then validate each kernel in isolation via input replacement + re-execution.

    In dynamic mode a single compiled kernel may be invoked multiple times
    (with different shapes).  When the FIFO queue for a kernel name is
    exhausted, we refill it from the original list so the same KernelInfo
    can be reused for subsequent invocations.
    """

    kernel_queues: dict[str, deque[KernelInfo]] = defaultdict(deque)
    for kernel in all_kernels:
        name = kernel.kernel_name or ""
        kernel_queues[name].append(kernel)

    is_dynamic = any(
        g.is_dynamic
        for g in (compile_session.graphs if compile_session else [])
    )
    original_queues: dict[str, list[KernelInfo]] | None = None
    if is_dynamic:
        original_queues = {k: list(v) for k, v in kernel_queues.items()}

    kernel_reports: list[KernelReport] = []
    matched_count = 0
    unmatched_captures: list[CaptureRecord] = []

    for capture in captures:
        name = capture.kernel_name
        queue = kernel_queues.get(name)

        if not queue and original_queues is not None and name in original_queues:
            kernel_queues[name] = deque(original_queues[name])
            queue = kernel_queues[name]

        if queue:
            kernel = queue.popleft()
            matched_count += 1
            dbg(
                f"[Match] capture '{name}' → {kernel.kernel_id} "
                f"(in={len(capture.input_tensors)}, out={len(capture.output_tensors)})"
            )

            g_ctx = find_graph_fn(kernel)
            kr = validate_kernel(
                kernel, capture, g_ctx, captor, comparator, cpu_offload
            )
            kr._capture = capture
            kr._kernel_info = kernel
            kernel_reports.append(kr)
        else:
            unmatched_captures.append(capture)

    if unmatched_captures:
        seen: set[str] = set()
        for cap in unmatched_captures:
            if cap.kernel_name not in seen:
                seen.add(cap.kernel_name)

    unmatched_kernels = [k for q in kernel_queues.values() for k in q]

    print(
        f"[PrecisionSession] Matched {matched_count}/{len(captures)} "
        f"runtime captures to {matched_count}/{len(all_kernels)} KernelInfos"
    )
    if unmatched_captures:
        print(f"  {len(unmatched_captures)} captures unmatched (template/extern kernels)")
    if unmatched_kernels:
        print(f"  {len(unmatched_kernels)} KernelInfos never executed")

    return kernel_reports


# ------------------------------------------------------------------
# Single-kernel validation
# ------------------------------------------------------------------

def validate_kernel(
    kernel: KernelInfo,
    capture: CaptureRecord,
    g_ctx: GraphContext | None,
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

    if g_ctx is None or not g_ctx.buffer_values:
        return _make_skip_report("no buffer values available")

    arg_to_buffer = kernel._arg_to_buffer
    if not arg_to_buffer:
        return _make_skip_report("no arg_to_buffer mapping")

    if not kernel._input_buffer_names:
        return _make_skip_report("initialization kernel (no input buffers)")

    if cpu_offload:
        migrate_capture_to_device(capture, g_ctx)

    reexec_result = reexecute_with_eager_inputs(
        kernel, capture, g_ctx, captor
    )

    warning: str | None = None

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

            ref = g_ctx.buffer_values.get(buf_name)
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
            orig_strides = g_ctx._buffer_orig_strides.get(buf_name)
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
            direct_compare(kernel, capture, g_ctx, comparator)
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


def _derive_kernel_status(results: list[ComparisonResult]) -> str:
    """Derive overall kernel status from individual output comparison results."""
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
    buffer_values = g_ctx.buffer_values
    primals_input = g_ctx._primals_input_values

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

            if buf_name is None or buf_name not in effective_values:
                unreplaced_bufs.append(buf_name or f"?({arg_name})")
                dbg(
                    f"[ReExec] {kernel.kernel_id}: input {arg_name} "
                    f"→ buf={buf_name}, no eager ref, keeping runtime value"
                )
                input_comparisons.append(InputComparisonResult(
                    arg_name=arg_name,
                    buf_name=buf_name,
                    shape=list(raw_arg.shape),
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
                    shape=list(raw_arg.shape),
                    dtype=str(raw_arg.dtype),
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
                    shape=list(raw_arg.shape),
                    dtype=str(raw_arg.dtype),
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
                arg_name, buf_name, runtime_t, target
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
                    shape=list(runtime_input.shape),
                    dtype=str(runtime_input.dtype),
                    status="replaced",
                )
        diff = (rt - eg).abs()
        max_abs = diff.max().item()
        mean_abs = diff.mean().item()
        denom = eg.abs().clamp(min=1e-12)
        max_rel = (diff / denom).max().item()
        return InputComparisonResult(
            arg_name=arg_name, buf_name=buf_name,
            shape=list(runtime_input.shape),
            dtype=str(runtime_input.dtype),
            max_abs_diff=max_abs,
            mean_abs_diff=mean_abs,
            max_rel_diff=max_rel,
            status="replaced",
        )
    except Exception:
        return InputComparisonResult(
            arg_name=arg_name, buf_name=buf_name,
            shape=list(runtime_input.shape),
            dtype=str(runtime_input.dtype),
            status="replaced",
        )


# ------------------------------------------------------------------
# Direct comparison (fallback)
# ------------------------------------------------------------------

def direct_compare(
    kernel: KernelInfo,
    capture: CaptureRecord,
    g_ctx: GraphContext,
    comparator: TensorComparator,
) -> list[ComparisonResult]:
    """Fallback: compare captured outputs directly against eager refs
    (without input replacement). Used when re-execution infra is missing."""
    results: list[ComparisonResult] = []
    kernel_name = kernel.kernel_name or ""
    arg_to_buffer = kernel._arg_to_buffer

    captured_output_by_buf = map_captured_outputs(capture, arg_to_buffer)

    for buf_name in kernel._output_buffer_names:
        ref = g_ctx.buffer_values.get(buf_name)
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
    """Build runtime_index -> arg_name mapping.

    For Triton backends, uses ``triton_meta['signature']`` to resolve
    parameter names (``in_ptr0``, ``out_ptr0``, etc.).

    For MLIR/DVM backends (no ``triton_meta``), falls back to positional
    names ``arg_0``, ``arg_1``, ... derived from ``input_indices`` and
    ``output_indices`` stored in the capture record.
    """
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
# Graph-level comparison
# ------------------------------------------------------------------

def compare_graph_outputs(
    g_ctx: GraphContext,
    comparator: TensorComparator,
) -> GraphComparisonResult:
    """Compare compiled graph outputs against eager interpreter outputs.

    Returns a ``GraphComparisonResult`` with per-output-tensor comparisons.
    """
    graph_id = g_ctx.graph_id
    graph_type = g_ctx.graph_type
    label = f"graph_{graph_id}"

    compiled = g_ctx._compiled_outputs
    eager = g_ctx._eager_outputs

    if compiled is None or eager is None:
        reason = []
        if compiled is None:
            reason.append("no compiled outputs")
        if eager is None:
            reason.append("no eager outputs")
        return GraphComparisonResult(
            graph_id=graph_id,
            graph_type=graph_type,
            status="SKIP",
            error="; ".join(reason),
        )

    compiled_tensors = [t for t in compiled if isinstance(t, torch.Tensor)]
    eager_tensors = [t for t in eager if isinstance(t, torch.Tensor)]

    if not compiled_tensors or not eager_tensors:
        return GraphComparisonResult(
            graph_id=graph_id,
            graph_type=graph_type,
            status="SKIP",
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
                kernel_name=f"graph_{graph_id}",
            )
            cmp.graph_type = graph_type
            output_cmps.append(cmp)
        except Exception as e:
            output_cmps.append(ComparisonResult(
                kernel_id=label, output_idx=i,
                ref_provider="eager_graph", status="ERROR",
                error=str(e),
            ))

    if len(compiled_tensors) != len(eager_tensors):
        dbg(
            f"[GraphCmp] graph {graph_id}: output count mismatch "
            f"compiled={len(compiled_tensors)} eager={len(eager_tensors)}, "
            f"compared first {n}"
        )

    overall = _derive_graph_status(output_cmps)

    return GraphComparisonResult(
        graph_id=graph_id,
        graph_type=graph_type,
        status=overall,
        output_comparisons=output_cmps,
    )


def _derive_graph_status(results: list[ComparisonResult]) -> str:
    """Derive overall graph comparison status from individual output results."""
    if any(r.status == "FAIL" for r in results):
        return "FAIL"
    if any(r.status == "ERROR" for r in results):
        return "ERROR"
    if all(r.status == "SKIP" for r in results):
        return "SKIP"
    return "PASS"
