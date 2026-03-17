from __future__ import annotations

import sys

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from .schema import ValidationReport, ComparisonResult

if TYPE_CHECKING:
    from .schema import ValidationReport


class Reporter(ABC):
    """Abstract base class for validation result reporters."""

    @abstractmethod
    def report(self, validation_report: ValidationReport) -> None:
        ...


def _supports_color() -> bool:
    return hasattr(sys.stdout, "isatty") and sys.stdout.isatty()


def _c(text: str, code: str) -> str:
    if not _supports_color():
        return text
    return f"\033[{code}m{text}\033[0m"


def _status_str(status: str) -> str:
    colors = {"PASS": "32", "FAIL": "31", "ERROR": "33", "SKIP": "90"}
    return _c(f"[{status:5s}]", colors.get(status, "0"))


class ConsoleReporter(Reporter):
    """Terminal reporter with kernel-level results grouped by graph."""

    def report(self, vr: ValidationReport) -> None:
        sep = "=" * 80

        print(f"\n{sep}")
        print(f"  Validator Precision Validation Report")
        print(f"  Accelerator: {vr.accelerator} | Time: {vr.timestamp}")
        print(sep)

        if vr.kernel_results:
            print(f"\n  {_c('── Kernel-Level Results ──', '1')}")
            current_graph: str | None = None
            for r in vr.kernel_results:
                graph_id = r.kernel_id.split("_")[1] if "_" in r.kernel_id else "?"
                gtype = r.graph_type if r.graph_type else "forward"
                graph_key = f"Graph {graph_id} ({gtype})"
                if graph_key != current_graph:
                    current_graph = graph_key
                    print(f"  {current_graph}:")
                self._print_result(r, indent=4)

        print(f"\n  {_c('── Summary ──', '1')}")
        k_total = len(vr.kernel_results)
        k_pass = sum(1 for r in vr.kernel_results if r.status == "PASS")
        k_fail = sum(1 for r in vr.kernel_results if r.status == "FAIL")
        k_err = sum(1 for r in vr.kernel_results if r.status == "ERROR")
        k_skip = sum(1 for r in vr.kernel_results if r.status == "SKIP")
        print(
            f"  Kernel: {k_total} total | {k_pass} pass | {k_fail} fail "
            f"| {k_err} error | {k_skip} skip"
        )
        print(f"  Tolerance: atol={vr.atol}, rtol={vr.rtol}")
        print(sep)


    @staticmethod
    def _print_result(r: ComparisonResult, indent: int = 2):
        pad = " " * indent
        status = _status_str(r.status)

        if r.status == "ERROR":
            print(f"{pad}{status} {r.kernel_id}: {r.error or 'unknown error'}")
        elif r.status == "SKIP":
            print(f"{pad}{status} {r.kernel_id}: {r.reason or ''}")
        else:
            name_part = f" ({r.kernel_name})" if r.kernel_name else ""
            print(
                f"{pad}{status} {r.kernel_id}{name_part} "
                f"output[{r.output_idx}] ({r.dtype}, {r.shape}):"
            )
            print(f"{pad}        max_abs_diff  = {r.max_abs_diff:.6e}")
            print(f"{pad}        mean_abs_diff = {r.mean_abs_diff:.6e}")
            print(f"{pad}        max_rel_diff  = {r.max_rel_diff:.6e}")
            if r.status == "FAIL":
                print(
                    f"{pad}        mismatched    = {r.num_mismatched}/{r.total_elements} "
                    f"({r.mismatch_ratio:.2%})"
                )
            if r.warning:
                print(f"{pad}        {_c('WARNING', '33')}: {r.warning}")
