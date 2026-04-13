from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch


class Patcher:
    """Monkey-patch manager that tracks and restores patched attributes."""

    def __init__(self):
        self._patched: list[tuple] = []

    def patch(self, obj, name: str, new_fn):
        old_fn = getattr(obj, name)
        setattr(obj, name, new_fn)
        self._patched.append((obj, name, old_fn))

    def restore(self):
        for obj, name, old_fn in reversed(self._patched):
            setattr(obj, name, old_fn)
        self._patched.clear()


@dataclass
class KernelInfo:
    """Metadata for a single fused kernel (compile-time)."""

    kernel_id: str
    kernel_name: str | None = None
    graph_type: str = "forward"
    source_code: str = ""
    input_names: list[str] = field(default_factory=list)
    output_names: list[str] = field(default_factory=list)

    _output_buffer_names: list[str] = field(default_factory=list, repr=False)
    _input_buffer_names: list[str] = field(default_factory=list, repr=False)
    _arg_to_buffer: dict[str, str] = field(default_factory=dict, repr=False)
    _inplace_input_map: dict[str, str] = field(default_factory=dict, repr=False)


@dataclass
class CaptureRecord:
    """Runtime I/O capture for a single kernel call."""

    call_idx: int
    kernel_name: str
    input_tensors: list[Any]
    output_tensors: list[Any]
    input_shapes: list[tuple]
    output_shapes: list[tuple]

    autotuner_ref: Any = None
    input_indices: list[int] | None = None
    output_indices: list[int] | None = None
    _raw_args: tuple | None = None
    _raw_kwargs: dict | None = None
    input_arg_names: list[str] | None = None


@dataclass
class ComparisonResult:
    """Precision comparison result for a single output tensor."""

    kernel_id: str
    output_idx: int
    ref_provider: str
    status: str  # PASS / FAIL / ERROR / SKIP

    max_abs_diff: float = 0.0
    mean_abs_diff: float = 0.0
    max_rel_diff: float = 0.0
    num_mismatched: int = 0
    total_elements: int = 0
    mismatch_ratio: float = 0.0

    shape: list[int] = field(default_factory=list)
    stride: list[int] = field(default_factory=list)
    dtype: str = ""
    atol: float = 0.0
    rtol: float = 0.0

    kernel_name: str = ""
    graph_type: str = ""
    error: str | None = None
    reason: str | None = None
    warning: str | None = None


@dataclass
class InputComparisonResult:
    """Comparison result for a single kernel input tensor (eager vs runtime)."""

    arg_name: str
    buf_name: str | None = None
    fx_node_name: str | None = None
    shape: list[int] = field(default_factory=list)
    stride: list[int] = field(default_factory=list)
    dtype: str = ""
    eager_shape: list[int] = field(default_factory=list)
    eager_stride: list[int] = field(default_factory=list)
    max_abs_diff: float = 0.0
    mean_abs_diff: float = 0.0
    max_rel_diff: float = 0.0
    status: str = "replaced"  # "replaced" | "kept_runtime"


@dataclass
class InvocationRecord:
    """Runtime data for a single invocation of a compiled graph.

    Each time a compiled graph's ``mod.call`` is executed during the capture
    window, one ``InvocationRecord`` is created.  It holds:

    * **call_args / compiled_outputs** -- cloned I/O at graph boundaries.
    * **captures** -- the ``CaptureRecord`` list for kernels fired inside
      this invocation (populated by the captor via ``_GLOBAL_CTX``).
    * **buffer_values / _primals_input_values** -- per-invocation eager
      reference values, populated by ``run_invocation_eager``.
    """

    graph_id: int
    invocation_idx: int
    call_args: list | None = None
    compiled_outputs: list | None = None
    captures: list[CaptureRecord] = field(default_factory=list)

    buffer_values: dict[str, torch.Tensor] = field(default_factory=dict)
    _primals_input_values: dict[str, torch.Tensor] = field(default_factory=dict)
    _buffer_orig_strides: dict[str, tuple[int, ...]] = field(default_factory=dict)
    _eager_inputs: list | None = None
    _eager_outputs: list | None = None


@dataclass
class KernelReport:
    """Aggregated report for a single kernel (all inputs + outputs)."""

    kernel_id: str
    kernel_name: str
    graph_type: str
    in_bufs: list[str] = field(default_factory=list)
    out_bufs: list[str] = field(default_factory=list)
    input_comparisons: list[InputComparisonResult] = field(default_factory=list)
    output_comparisons: list[ComparisonResult] = field(default_factory=list)
    warning: str | None = None
    status: str = "PASS"  # PASS / FAIL / SKIP / ERROR

    _capture: CaptureRecord | None = field(default=None, repr=False)
    _kernel_info: KernelInfo | None = field(default=None, repr=False)
    _invocation: InvocationRecord | None = field(default=None, repr=False)


@dataclass
class GraphComparisonResult:
    """Graph-level precision comparison (compiled outputs vs eager outputs)."""

    graph_id: int
    graph_type: str
    status: str = "SKIP"  # PASS / FAIL / SKIP / ERROR
    input_comparisons: list[ComparisonResult] = field(default_factory=list)
    output_comparisons: list[ComparisonResult] = field(default_factory=list)
    error: str | None = None


@dataclass
class InvocationReport:
    """Report for a single runtime invocation of a compiled graph."""

    invocation_idx: int
    kernel_reports: list[KernelReport] = field(default_factory=list)
    graph_comparison: GraphComparisonResult | None = None


@dataclass
class GraphReport:
    """Report for a single computation graph (compile-time metadata + per-invocation results)."""

    graph_id: int
    graph_name: str | None
    graph_type: str
    kernel_count: int
    annotated_gm_source: str
    invocation_reports: list[InvocationReport] = field(default_factory=list)


@dataclass
class ValidationReport:
    """Complete validation report containing all comparison results."""

    accelerator: str
    timestamp: str
    tolerance_policy: str = "dtype_aware"

    kernel_results: list[ComparisonResult] = field(default_factory=list)
    graph_reports: list[GraphReport] = field(default_factory=list)

    total: int = 0
    passed: int = 0
    failed: int = 0
    errors: int = 0
    skipped: int = 0

    def update_summary(self):
        self.total = len(self.kernel_results)
        self.passed = sum(1 for r in self.kernel_results if r.status == "PASS")
        self.failed = sum(1 for r in self.kernel_results if r.status == "FAIL")
        self.errors = sum(1 for r in self.kernel_results if r.status == "ERROR")
        self.skipped = sum(1 for r in self.kernel_results if r.status == "SKIP")


class GraphContext:
    """Compile-time context for a single computation graph partition.

    Holds compile-time metadata (kernels, buffer mappings, graph module).
    Runtime per-call data lives in ``InvocationRecord`` instances stored
    in ``self.invocations``.
    """

    def __init__(self, graph_id: int):
        self.graph_id = graph_id
        self.graph_name: str | None = None
        self.kernels: list[KernelInfo] = []
        self.kernel_count: int = 0
        self.graph_module: Any | None = None
        self.real_flat_args: list | None = None
        self.buffer_to_fx_node: dict[str, Any] = {}
        self.buffer_to_value_spec: dict[str, tuple[Any, tuple[int, ...] | None]] = {}
        self._buffer_mapper: Any | None = None
        self.is_backward: bool = False
        self.is_inference: bool = False
        self.is_dynamic: bool = False
        self.graph_type: str = "forward"

        self.invocations: list[InvocationRecord] = []
        self._invocation_count: int = 0

    def add_kernel(self, kernel: KernelInfo):
        self.kernels.append(kernel)
        self.kernel_count += 1

    def create_invocation(self) -> InvocationRecord:
        inv = InvocationRecord(
            graph_id=self.graph_id,
            invocation_idx=self._invocation_count,
        )
        self.invocations.append(inv)
        self._invocation_count += 1
        return inv


class CompileSession:
    """Tracks state for a single torch.compile session."""

    def __init__(self):
        self.graphs: list[GraphContext] = []
        self.graph_count: int = 0
        self.kernel_count: int = 0

    def create_graph(self) -> GraphContext:
        ctx = GraphContext(self.graph_count)
        self.graphs.append(ctx)
        self.graph_count += 1
        return ctx

    def reset_invocations(self):
        """Clear all runtime invocation data across all graphs."""
        for g in self.graphs:
            g.invocations.clear()
            g._invocation_count = 0


class GlobalContext:
    """Singleton holding mutable state shared across compilation and runtime."""

    session: CompileSession | None = None
    current_graph: GraphContext | None = None
    current_invocation: InvocationRecord | None = None
    capture_active: bool = False


_GLOBAL_CTX = GlobalContext()
