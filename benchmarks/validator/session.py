"""PrecisionSession — orchestration layer for kernel-level precision validation.

Delegates compile-time hook installation, eager interpreter execution,
and kernel-level validation to dedicated modules:

- ``hooks``: GraphLowering patches and define_kernel callback
- ``eager``: FX Interpreter execution and buffer value extraction
- ``kernel_validation``: capture matching, re-execution, and comparison
"""

from __future__ import annotations

import datetime
import os
import torch
from typing import Any, Callable, TYPE_CHECKING

from .schema import Patcher, CompileSession, GraphContext, _GLOBAL_CTX, \
    KernelInfo, KernelReport, ValidationReport, GraphReport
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
            atol: float = 1e-5,
            rtol: float = 1e-5,
            verbose: bool = False,
            cpu_offload: bool = False,
            graph_level: bool = True,
            dump_dir: str | None = None,
    ):
        self._accelerator_spec = accelerator
        self._reporters = reporters or [ConsoleReporter()]
        self.atol = atol
        self.rtol = rtol
        self.cpu_offload = cpu_offload
        self.graph_level = graph_level
        self._dump_dir = dump_dir

        if verbose:
            os.environ["VALIDATOR_DEBUG"] = "1"

        self._accelerator: BackendAdapter | None = None
        self._compile_session: CompileSession | None = None
        self._patcher = Patcher()
        self._comparator = TensorComparator(atol=atol, rtol=rtol)

    # ------------------------------------------------------------------
    # Context manager
    # ------------------------------------------------------------------

    def __enter__(self):
        self._accelerator = self._resolve_accelerator()
        self._compile_session = CompileSession()
        _GLOBAL_CTX.session = self._compile_session
        _GLOBAL_CTX.current_graph = None

        self._disable_inductor_cache()
        _hooks.install_graph_hook(self._patcher, self.cpu_offload)

        callback = _hooks.build_define_kernel_callback()
        self._accelerator.install_scheduling_hook(
            self._patcher, self._compile_session, on_define_kernel=callback
        )
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._patcher.restore()
        self._restore_inductor_cache()
        _GLOBAL_CTX.session = None
        _GLOBAL_CTX.current_graph = None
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

        This is the shared validation core used by both ``validate()`` (which
        captures I/O internally) and the ``validator.enable()`` / ``capture()``
        / ``report()`` auto API (which captures I/O externally).

        Args:
            captor: An ``IOCaptor`` instance whose ``captures`` list has been
                populated by a previous forward (and optionally backward) pass.
        """
        assert self._compile_session is not None, (
            "No compile session — call within PrecisionSession context "
            "or after validator.enable()"
        )

        _eager.run_deferred_eager(self._compile_session, self.cpu_offload)

        all_kernels = self._compile_session.all_kernels

        print(
            f"\n[Validator] Captured {len(captor.captures)} runtime kernel calls, "
            f"{len(all_kernels)} compile-time KernelInfo schemas"
        )

        kernel_reports = _kv.match_and_validate(
            self._compile_session,
            all_kernels,
            captor.captures,
            captor,
            self._comparator,
            self.cpu_offload,
            self._find_graph_context,
        )

        kernel_by_graph: dict[int, list] = {}
        for kr in kernel_reports:
            graph_id = self._graph_id_for_kernel_id(kr.kernel_id)
            kernel_by_graph.setdefault(graph_id, []).append(kr)

        graph_reports: list[GraphReport] = []
        for g_ctx in self._compile_session.graphs:
            gm_source = build_annotated_gm_source(g_ctx)
            g_kernel_reports = kernel_by_graph.get(g_ctx.graph_id, [])

            graph_cmp = None
            if self.graph_level:
                graph_cmp = _kv.compare_graph_outputs(g_ctx, self._comparator)

            graph_reports.append(GraphReport(
                graph_id=g_ctx.graph_id,
                graph_name=g_ctx.graph_name,
                graph_type=g_ctx.graph_type,
                kernel_count=len(g_ctx.kernels),
                annotated_gm_source=gm_source,
                kernel_reports=g_kernel_reports,
                graph_comparison=graph_cmp,
            ))

        flat_results = []
        for kr in kernel_reports:
            for oc in kr.output_comparisons:
                oc.warning = kr.warning
                flat_results.append(oc)

        report = ValidationReport(
            accelerator=self._accelerator.name,
            timestamp=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            atol=self.atol,
            rtol=self.rtol,
            kernel_results=flat_results,
            graph_reports=graph_reports,
        )
        report.update_summary()

        if self._dump_dir and report.failed > 0:
            self._dump_failed_kernels(kernel_reports)

        for reporter in self._reporters:
            reporter.report(report)

        return report

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    
    def _dump_failed_kernels(self, kernel_reports: list[KernelReport]):
        """Save eager I/O and captured outputs for each FAIL kernel."""
        os.makedirs(self._dump_dir, exist_ok=True)
        dumped = 0

        for kr in kernel_reports:
            if kr.status != "FAIL":
                continue

            g_ctx = self._find_graph_for_kernel_id(kr.kernel_id)
            if g_ctx is None or not g_ctx.buffer_values:
                continue

            data = {
                "kernel_id": kr.kernel_id,
                "kernel_name": kr.kernel_name,
                "graph_type": kr.graph_type,
                "in_bufs": kr.in_bufs,
                "out_bufs": kr.out_bufs,
                "eager_inputs": {
                    buf: g_ctx.buffer_values[buf]
                    for buf in kr.in_bufs if buf in g_ctx.buffer_values
                },
                "eager_outputs": {
                    buf: g_ctx.buffer_values[buf]
                    for buf in kr.out_bufs if buf in g_ctx.buffer_values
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
                        "dtype": c.dtype,
                    }
                    for c in kr.output_comparisons
                ],
            }

            if kr._capture is not None:
                data["captured_outputs"] = [
                    t.detach().clone() if isinstance(t, torch.Tensor) else t
                    for t in kr._capture.output_tensors
                ]

            path = os.path.join(self._dump_dir, f"{kr.kernel_id}.pt")
            torch.save(data, path)
            dumped += 1

        print(f"[Validator] Dumped {dumped} failed kernel(s) to {self._dump_dir}/")


    def _find_graph_context(self, kernel: KernelInfo) -> GraphContext | None:
        if self._compile_session is None:
            return None
        for g in self._compile_session.graphs:
            if kernel in g.kernels:
                return g
        return None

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

    @staticmethod
    def _graph_id_for_kernel_id(kernel_id: str) -> int:
        """Extract graph_id from kernel_id like 'kernel_0_3'."""
        parts = kernel_id.split("_")
        if len(parts) >= 2:
            try:
                return int(parts[1])
            except ValueError:
                pass
        return 0

    def _disable_inductor_cache(self):
        try:
            from torch._inductor import config as inductor_config
            self._saved_cache_cfg = {
                "force_disable_caches": getattr(inductor_config, "force_disable_caches", False),
            }
            inductor_config.force_disable_caches = True
        except ImportError:
            self._saved_cache_cfg = {}

    def _restore_inductor_cache(self):
        try:
            from torch._inductor import config as inductor_config
            for key, val in self._saved_cache_cfg.items():
                setattr(inductor_config, key, val)
        except ImportError:
            pass

    def _empty_report(self) -> ValidationReport:
        return ValidationReport(
            accelerator=self._accelerator.name if self._accelerator else "unknown",
            timestamp=datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            atol=self.atol,
            rtol=self.rtol,
        )
