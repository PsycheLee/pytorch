from __future__ import annotations

import re
import sys
from abc import ABC, abstractmethod
from collections import defaultdict
from typing import TYPE_CHECKING

from .schema import (
    ValidationReport, ComparisonResult, GraphReport, InvocationReport,
    GraphComparisonResult, KernelReport, InputComparisonResult,
)

if TYPE_CHECKING:
    from .schema import GraphContext


class Reporter(ABC):
    """Abstract base class for validation result reporters."""

    @abstractmethod
    def report(self, validation_report: ValidationReport) -> None:
        ...


# ------------------------------------------------------------------
# Color helpers
# ------------------------------------------------------------------

def _supports_color() -> bool:
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def _c(text: str, code: str) -> str:
    if not _supports_color():
        return text
    return f"\033[{code}m{text}\033[0m"


def _status_str(status: str) -> str:
    colors = {"PASS": "32", "FAIL": "31", "ERROR": "33", "SKIP": "90"}
    return _c(f"[{status:5s}]", colors.get(status, "0"))


def _status_str_lower(status: str) -> str:
    colors = {"PASS": "32", "FAIL": "31", "ERROR": "33", "SKIP": "90"}
    return _c(f"[{status.lower():5s}]", colors.get(status, "0"))


# ------------------------------------------------------------------
# Annotated GraphModule source builder
# ------------------------------------------------------------------

_NODE_ASSIGN_RE = re.compile(
    r"^(\s+)"           # leading whitespace
    r"(\w+)"            # node name (assignment target)
    r"(?::.*?)?"        # optional type annotation like : "f32[...]"
    r"\s*="             # assignment
)


def build_annotated_gm_source(g_ctx: GraphContext) -> str:
    """Build a readable GraphModule source with buffer names annotated."""
    gm = g_ctx.graph_module
    if gm is None:
        return "(graph module not available)"

    node_to_bufs: dict[str, list[str]] = defaultdict(list)
    for buf_name, fx_node in g_ctx.buffer_to_fx_node.items():
        node_name = fx_node.name if hasattr(fx_node, "name") else str(fx_node)
        node_to_bufs[node_name].append(buf_name)

    try:
        source = gm.print_readable(print_output=False)
    except Exception:
        try:
            source = gm.code
        except Exception:
            return "(unable to retrieve graph module source)"

    if not source:
        return "(empty graph module source)"

    lines = source.split("\n")
    annotated: list[str] = []
    for line in lines:
        m = _NODE_ASSIGN_RE.match(line)
        if m:
            node_name = m.group(2)
            bufs = node_to_bufs.get(node_name)
            if bufs:
                sorted_bufs = sorted(bufs)
                comment = "  # " + ", ".join(sorted_bufs)
                stripped = line.rstrip()
                annotated.append(stripped + comment)
                continue
        annotated.append(line)

    return "\n".join(annotated)


# ------------------------------------------------------------------
# Console reporter
# ------------------------------------------------------------------

class ConsoleReporter(Reporter):
    """Terminal reporter with per-invocation kernel-level results."""

    def report(self, vr: ValidationReport) -> None:
        sep = "=" * 80

        print(f"\n{sep}")
        print(f"  Validator Precision Validation Report")
        print(f"  Accelerator: {vr.accelerator} | Time: {vr.timestamp}")
        print(sep)

        has_graph_cmp = any(
            inv_r.graph_comparison is not None
            and inv_r.graph_comparison.status != "SKIP"
            for gr in vr.graph_reports
            for inv_r in gr.invocation_reports
        )
        if has_graph_cmp:
            print(f"\n  {_c('── Graph-Level Results ──', '1')}")
            for gr in vr.graph_reports:
                for inv_r in gr.invocation_reports:
                    if inv_r.graph_comparison is not None:
                        self._print_graph_comparison(gr, inv_r)

        if vr.graph_reports:
            print(f"\n  {_c('── Kernel-Level Results ──', '1')}")
            for gr in vr.graph_reports:
                self._print_graph_report(gr)

        self._print_summary(vr)
        print(sep)

    # -- graph --

    def _print_graph_report(self, gr: GraphReport) -> None:
        header = f"Graph {gr.graph_id}:"
        print(f"\n{header}")

        if gr.graph_name:
            print(f"    graph name: {gr.graph_name}")
        print(f"    graph type: {gr.graph_type}")
        print(f"    kernel count: {gr.kernel_count}")

        if gr.annotated_gm_source:
            print(f"    gm:")
            for line in gr.annotated_gm_source.split("\n"):
                print(f"    {line}")
            print()

        for inv_r in gr.invocation_reports:
            if len(gr.invocation_reports) > 1:
                print(f"    --- Invocation {inv_r.invocation_idx} ---")
            for kr in inv_r.kernel_reports:
                self._print_kernel_report(kr)

    # -- graph comparison --

    def _print_graph_comparison(self, gr: GraphReport, inv_r: InvocationReport) -> None:
        gc = inv_r.graph_comparison
        if gc is None:
            return
        status = _status_str(gc.status)
        name_part = f" ({gr.graph_name})" if gr.graph_name else ""
        inv_part = f" inv {inv_r.invocation_idx}" if len(gr.invocation_reports) > 1 else ""
        print(f"\n    {status} Graph {gc.graph_id}{name_part}{inv_part} [{gr.graph_type}]:")

        if gc.status == "SKIP":
            print(f"        {gc.error or 'skipped'}")
            return
        if gc.status == "ERROR":
            print(f"        {gc.error or 'unknown error'}")
            return

        if gc.input_comparisons:
            print(f"        inputs:")
            for r in gc.input_comparisons:
                in_status = _status_str_lower(r.status)
                stride_part = f", stride={r.stride}" if r.stride else ""
                if r.status in ("PASS", "FAIL"):
                    print(
                        f"        {in_status} input[{r.output_idx}] ({r.dtype}, {r.shape}{stride_part}): "
                        f"max_abs={r.max_abs_diff:.6e}, "
                        f"mean_abs={r.mean_abs_diff:.6e}, "
                        f"max_rel={r.max_rel_diff:.6e}"
                    )
                    if r.status == "FAIL":
                        print(
                            f"                mismatched = {r.num_mismatched}/{r.total_elements} "
                            f"({r.mismatch_ratio:.2%})"
                        )
                elif r.status == "SKIP":
                    print(f"        {in_status} input[{r.output_idx}]: {r.reason or ''}")
                elif r.status == "ERROR":
                    print(f"        {in_status} input[{r.output_idx}]: {r.error or 'unknown error'}")

        if gc.output_comparisons:
            print(f"        outputs:")

        for r in gc.output_comparisons:
            out_status = _status_str_lower(r.status)
            stride_part = f", stride={r.stride}" if r.stride else ""
            if r.status in ("PASS", "FAIL"):
                print(
                    f"        {out_status} output[{r.output_idx}] ({r.dtype}, {r.shape}{stride_part}): "
                    f"max_abs={r.max_abs_diff:.6e}, "
                    f"mean_abs={r.mean_abs_diff:.6e}, "
                    f"max_rel={r.max_rel_diff:.6e}"
                )
                if r.status == "FAIL":
                    print(
                        f"                mismatched = {r.num_mismatched}/{r.total_elements} "
                        f"({r.mismatch_ratio:.2%})"
                    )
            elif r.status == "SKIP":
                print(f"        {out_status} output[{r.output_idx}]: {r.reason or ''}")
            elif r.status == "ERROR":
                print(f"        {out_status} output[{r.output_idx}]: {r.error or 'unknown error'}")

    # -- kernel --

    def _print_kernel_report(self, kr: KernelReport) -> None:
        status = _status_str(kr.status)
        print(f"    {status} {kr.kernel_id}:")
        print(f"        kernel_name: {kr.kernel_name}")
        print(f"        in_bufs: {kr.in_bufs}")
        print(f"        out_bufs: {kr.out_bufs}")

        if kr.input_comparisons:
            print(f"        inputs:")
            for ic in kr.input_comparisons:
                self._print_input_comparison(ic)

        if kr.output_comparisons:
            print(f"        outputs:")
            for oc in kr.output_comparisons:
                self._print_output_comparison(oc)

        if kr.warning:
            print(f"        {_c('WARNING', '33')}: {kr.warning}")
        print()

    # -- input comparison --

    @staticmethod
    def _print_input_comparison(ic: InputComparisonResult) -> None:
        id_parts = [p for p in [ic.buf_name, ic.fx_node_name] if p]
        id_str = f" ({', '.join(id_parts)})" if id_parts else ""

        stride_part = f", stride={ic.stride}" if ic.stride else ""
        runtime_info = f'runtime="{ic.dtype}, {ic.shape}{stride_part}"' if ic.dtype else ""

        eager_info = ""
        if ic.eager_shape:
            eager_stride_part = f", stride={ic.eager_stride}" if ic.eager_stride else ""
            eager_info = f' eager="{ic.eager_shape}{eager_stride_part}"'
            if ic.shape != ic.eager_shape or ic.stride != ic.eager_stride:
                eager_info += " [SHAPE/STRIDE MISMATCH]"

        if ic.status == "kept_runtime":
            print(
                f"            {ic.arg_name}{id_str}: "
                f"{runtime_info}{eager_info} [kept runtime]"
            )
        else:
            print(
                f"            {ic.arg_name}{id_str}: "
                f"{runtime_info}{eager_info} "
                f"max_abs={ic.max_abs_diff:.6e}, "
                f"mean_abs={ic.mean_abs_diff:.6e}, "
                f"max_rel={ic.max_rel_diff:.6e}"
            )

    # -- output comparison --

    @staticmethod
    def _print_output_comparison(r: ComparisonResult) -> None:
        status = _status_str_lower(r.status)

        if r.status == "ERROR":
            print(f"            {status} output[{r.output_idx}]: {r.error or 'unknown error'}")
        elif r.status == "SKIP":
            print(f"            {status} output[{r.output_idx}]: {r.reason or ''}")
        else:
            stride_part = f", stride={r.stride}" if r.stride else ""
            print(
                f"            {status} output[{r.output_idx}] ({r.dtype}, {r.shape}{stride_part}): "
                f"max_abs={r.max_abs_diff:.6e}, "
                f"mean_abs={r.mean_abs_diff:.6e}, "
                f"max_rel={r.max_rel_diff:.6e}"
            )
            if r.status == "FAIL":
                print(
                    f"            "
                    f"        mismatched = {r.num_mismatched}/{r.total_elements} "
                    f"({r.mismatch_ratio:.2%})"
                )

    # -- summary --

    @staticmethod
    def _print_summary(vr: ValidationReport) -> None:
        print(f"\n  {_c('── Summary ──', '1')}")

        graph_cmps = [
            inv_r.graph_comparison
            for gr in vr.graph_reports
            for inv_r in gr.invocation_reports
            if inv_r.graph_comparison is not None
        ]
        if graph_cmps:
            g_total = len(graph_cmps)
            g_pass = sum(1 for gc in graph_cmps if gc.status == "PASS")
            g_fail = sum(1 for gc in graph_cmps if gc.status == "FAIL")
            g_skip = sum(1 for gc in graph_cmps if gc.status == "SKIP")
            g_err = sum(1 for gc in graph_cmps if gc.status == "ERROR")
            print(
                f"  Graphs:  {g_total} total | {g_pass} pass | "
                f"{g_fail} fail | {g_skip} skip | {g_err} error"
            )

        n_invocations = sum(
            len(gr.invocation_reports) for gr in vr.graph_reports
        )
        if n_invocations > 1:
            print(f"  Invocations: {n_invocations}")

        all_outputs = vr.kernel_results
        k_total = len(all_outputs)
        k_pass = sum(1 for r in all_outputs if r.status == "PASS")
        k_fail = sum(1 for r in all_outputs if r.status == "FAIL")
        k_err = sum(1 for r in all_outputs if r.status == "ERROR")
        k_skip = sum(1 for r in all_outputs if r.status == "SKIP")

        n_kernels = sum(
            len(kr_list)
            for gr in vr.graph_reports
            for inv_r in gr.invocation_reports
            for kr_list in [inv_r.kernel_reports]
        )
        n_kernels_pass = sum(
            1 for gr in vr.graph_reports
            for inv_r in gr.invocation_reports
            for kr in inv_r.kernel_reports if kr.status == "PASS"
        )
        n_kernels_fail = sum(
            1 for gr in vr.graph_reports
            for inv_r in gr.invocation_reports
            for kr in inv_r.kernel_reports if kr.status == "FAIL"
        )
        n_kernels_skip = sum(
            1 for gr in vr.graph_reports
            for inv_r in gr.invocation_reports
            for kr in inv_r.kernel_reports if kr.status == "SKIP"
        )

        print(
            f"  Kernels: {n_kernels} total | {n_kernels_pass} pass | "
            f"{n_kernels_fail} fail | {n_kernels_skip} skip"
        )
        print(
            f"  Outputs: {k_total} total | {k_pass} pass | {k_fail} fail "
            f"| {k_err} error | {k_skip} skip"
        )
        print(f"  Tolerance: {vr.tolerance_policy}")
