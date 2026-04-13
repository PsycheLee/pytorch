"""PrecisionSession -- orchestration layer for kernel-level precision validation.

Delegates compile-time hook installation, eager interpreter execution,
and kernel-level validation to dedicated modules:

- ``hooks``: GraphLowering patches and define_kernel callback
- ``eager``: FX Interpreter execution and buffer value extraction
- ``kernel_validation``: per-invocation capture matching, re-execution,
  and comparison
"""

from __future__ import annotations

import datetime
import os
import torch
from typing import Any, Callable, TYPE_CHECKING

from .schema import Patcher, CompileSession, GraphContext, _GLOBAL_CTX, \
    KernelInfo, KernelReport, ValidationReport, GraphReport, InvocationReport
from .comparator import TensorComparator
from .report import ConsoleReporter, build_annotated_gm_source
from . import hooks as _hooks
from . import eager as _eager
from . import kernel_validation as _kv

if TYPE_CHECKING:
    from .backends import BackendAdapter
    from .captors import IOCaptor
    from .report import Reporter


class PrecisionSession:
    """Orchestrates kernel-level precision validation.

    Usage::

        with PrecisionSession() as session:
            compiled_model = torch.compile(model, backend="inductor")
            compiled_model(x)

            report = session.validate(compiled_model, x)
    """
    def __init__(
            self,
            accelerator: str | BackendAdapter | None = None,
            reporters: list[Reporter] | None = None,
            verbose: bool = False,
            cpu_offload: bool = False,
            graph_level: bool = True,
            dump_dir: str | None = None,
    ):
        self._accelerator_spec = accelerator
        self._reporters = reporters or [ConsoleReporter()]
        self.cpu_offload = cpu_offload
        self.graph_level = graph_level
        self._dump_dir = dump_dir

        if verbose:
            os.environ["VALIDATOR_DEBUG"] = "1"

        self._accelerator: BackendAdapter | None = None
        self._compile_session: CompileSession | None = None
        self._patcher = Patcher()
        self._comparator = TensorComparator()

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self):
        self._accelerator = self._resolve_accelerator()
        self._compile_session = CompileSession()
        _GLOBAL_CTX.session = self._compile_session
        _GLOBAL_CTX.current_graph = None

        _hooks.install_graph_hook(self._patcher, self.cpu_offload)

        callback = _hooks.build_define_kernel_callback()
        self._accelerator.install_scheduling_hook(
            self._patcher, self._compile_session, on_define_kernel=callback
        )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._patcher.restore()
        _GLOBAL_CTX.session = None
        _GLOBAL_CTX.current_graph = None
        _GLOBAL_CTX.current_invocation = None
        _GLOBAL_CTX.capture_active = False

    # ------------------------------------------------------------------
    # Validation entry points
    # ------------------------------------------------------------------

    def validate(
        self,
        compiled_fn: Callable,
        *args: Any,
        loss_fn: Callable | None = None,
        **kwargs: Any,
    ) -> ValidationReport:
        """Run the compiled model, capture I/O, compare with eager references.

        Args:
            compiled_fn: ``torch.compile``-d callable.
            *args, **kwargs: Inputs forwarded to ``compiled_fn``.
            loss_fn: Optional callable ``(output) -> scalar`` to trigger
                backward pass for backward kernel validation.
        """
        assert self._compile_session is not None, "Must be called inside PrecisionSession context"

        self._compile_session.reset_invocations()

        runtime_patcher = Patcher()
        captor = self._accelerator.create_io_captor(cpu_offload=self.cpu_offload)
        captor.reset()

        if not captor.install(runtime_patcher):
            print("[PrecisionSession] Failed to install I/O captor")
            return self._empty_report()

        captor.active = True
        _GLOBAL_CTX.capture_active = True
        try:
            compiled_output = compiled_fn(*args, **kwargs)
            if loss_fn is not None:
                loss = loss_fn(compiled_output)
                loss.backward()
        finally:
            captor.active = False
            _GLOBAL_CTX.capture_active = False
            runtime_patcher.restore()

        return self.validate_captures(captor)

    def validate_captures(self, captor: IOCaptor) -> ValidationReport:
        """Validate using pre-captured I/O data without re-running the model.

        Iterates over all ``InvocationRecord`` instances created during the
        capture window, runs per-invocation deferred eager, and matches/
        validates captures independently per invocation.

        Args:
            captor: An ``IOCaptor`` instance (provides ``_original_run_fn``
                for kernel re-execution).
        """
        assert self._compile_session is not None, (
            "No compile session -- call within PrecisionSession context "
            "or after validator.enable()"
        )

        _eager.run_deferred_eager(self._compile_session, self.cpu_offload)

        total_captures = sum(
            len(inv.captures)
            for g in self._compile_session.graphs
            for inv in g.invocations
        )
        total_invocations = sum(
            len(g.invocations) for g in self._compile_session.graphs
        )
        total_kernels = sum(
            len(g.kernels) for g in self._compile_session.graphs
        )

        print(
            f"\n[Validator] {total_captures} kernel captures across "
            f"{total_invocations} invocations, "
            f"{total_kernels} compile-time KernelInfo schemas"
        )

        graph_reports: list[GraphReport] = []
        all_kernel_results: list = []

        for g_ctx in self._compile_session.graphs:
            gm_source = build_annotated_gm_source(g_ctx)
            inv_reports: list[InvocationReport] = []

            for inv in g_ctx.invocations:
                kr_list = _kv.match_and_validate_invocation(
                    g_ctx, inv, captor, self._comparator, self.cpu_offload
                )

                graph_cmp = None
                if self.graph_level:
                    graph_cmp = _kv.compare_graph_outputs(inv, self._comparator)

                inv_reports.append(InvocationReport(
                    invocation_idx=inv.invocation_idx,
                    kernel_reports=kr_list,
                    graph_comparison=graph_cmp,
                ))

                for kr in kr_list:
                    for oc in kr.output_comparisons:
                        oc.warning = kr.warning
                        all_kernel_results.append(oc)

            graph_reports.append(GraphReport(
                graph_id=g_ctx.graph_id,
                graph_name=g_ctx.graph_name,
                graph_type=g_ctx.graph_type,
                kernel_count=len(g_ctx.kernels),
                annotated_gm_source=gm_source,
                invocation_reports=inv_reports,
            ))

        report = ValidationReport(
            accelerator=self._accelerator.name,
            timestamp=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            tolerance_policy=self._comparator.policy_summary(),
            kernel_results=all_kernel_results,
            graph_reports=graph_reports,
        )
        report.update_summary()

        if self._dump_dir and report.failed > 0:
            self._dump_failed_kernels(graph_reports)

        for reporter in self._reporters:
            reporter.report(report)

        return report

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _dump_failed_kernels(self, graph_reports: list[GraphReport]):
        """Save eager I/O and captured outputs for each FAIL kernel."""
        os.makedirs(self._dump_dir, exist_ok=True)
        dumped = 0

        for gr in graph_reports:
            for inv_report in gr.invocation_reports:
                for kr in inv_report.kernel_reports:
                    if kr.status != "FAIL":
                        continue

                    inv = kr._invocation
                    if inv is None or not inv.buffer_values:
                        continue

                    data: dict[str, Any] = {
                        "kernel_id": kr.kernel_id,
                        "kernel_name": kr.kernel_name,
                        "graph_type": kr.graph_type,
                        "invocation_idx": inv.invocation_idx,
                        "in_bufs": kr.in_bufs,
                        "out_bufs": kr.out_bufs,
                        "eager_inputs": {
                            buf: inv.buffer_values[buf]
                            for buf in kr.in_bufs if buf in inv.buffer_values
                        },
                        "eager_outputs": {
                            buf: inv.buffer_values[buf]
                            for buf in kr.out_bufs if buf in inv.buffer_values
                        },
                        "comparison": [
                            {
                                "output_idx": c.output_idx,
                                "status": c.status,
                                "max_abs_diff": c.max_abs_diff,
                                "mean_abs_diff": c.mean_abs_diff,
                                "max_rel_diff": c.max_rel_diff,
                                "mismatch_ratio": c.mismatch_ratio,
                                "shape": c.shape,
                                "stride": c.stride,
                                "dtype": c.dtype,
                            }
                            for c in kr.output_comparisons
                        ],
                    }

                    if kr._capture is not None and kr._kernel_info is not None:
                        capture = kr._capture
                        kernel = kr._kernel_info
                        arg_to_buffer = kernel._arg_to_buffer
                        inplace_map = kernel._inplace_input_map

                        captured_inputs: dict[str, Any] = {}
                        if capture.input_arg_names:
                            for j, arg_name in enumerate(capture.input_arg_names):
                                if j >= len(capture.input_tensors):
                                    break
                                buf_name = inplace_map.get(arg_name) or arg_to_buffer.get(arg_name)
                                key = buf_name or arg_name
                                t = capture.input_tensors[j]
                                captured_inputs[key] = (
                                    t.detach().clone() if isinstance(t, torch.Tensor) else t
                                )
                        data["captured_inputs"] = captured_inputs

                        captured_outputs: dict[str, Any] = {}
                        if capture.output_indices:
                            idx_to_name = _kv.build_idx_to_arg_name(capture)
                            for k, out_idx in enumerate(capture.output_indices):
                                if k >= len(capture.output_tensors):
                                    break
                                arg_name = idx_to_name.get(out_idx)
                                buf_name = arg_to_buffer.get(arg_name) if arg_name else None
                                key = buf_name or arg_name or f"output_{k}"
                                t = capture.output_tensors[k]
                                captured_outputs[key] = (
                                    t.detach().clone() if isinstance(t, torch.Tensor) else t
                                )
                        data["captured_outputs"] = captured_outputs

                        data["arg_to_buffer"] = dict(arg_to_buffer)
                        data["input_arg_names"] = list(capture.input_arg_names or [])

                    suffix = f"_inv{inv.invocation_idx}"
                    path = os.path.join(self._dump_dir, f"{kr.kernel_id}{suffix}.pt")
                    torch.save(data, path)
                    dumped += 1

        print(f"[Validator] Dumped {dumped} failed kernel(s) to {self._dump_dir}/")

    def _resolve_accelerator(self) -> BackendAdapter:
        from .backends import BACKEND_REGISTRY

        if self._accelerator_spec is None:
            detection_order = ["gpu_triton", "npu_triton", "npu_mlir", "npu_dvm"]
            for name in detection_order:
                if name in BACKEND_REGISTRY:
                    adapter = BACKEND_REGISTRY[name]()
                    if adapter.is_available():
                        return adapter
            raise RuntimeError(
                "No available backend found. "
                f"Checked: {detection_order}"
            )

        if isinstance(self._accelerator_spec, str):
            if self._accelerator_spec not in BACKEND_REGISTRY:
                raise ValueError(
                    f"Unknown accelerator '{self._accelerator_spec}'. "
                    f"Available: {list(BACKEND_REGISTRY.keys())}"
                )
            return BACKEND_REGISTRY[self._accelerator_spec]()
        return self._accelerator_spec

    def _empty_report(self) -> ValidationReport:
        return ValidationReport(
            accelerator=self._accelerator.name if self._accelerator else "unknown",
            timestamp=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            tolerance_policy=self._comparator.policy_summary(),
        )
