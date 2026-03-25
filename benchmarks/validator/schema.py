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
    """Metadata for a single fused kernel."""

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

    def __repr__(self) -> str:
        return (
            f"<KernelInfo id={self.kernel_id} name={self.kernel_name} \n"
            f"source code: \n{self.source_code}\n"
            f"input names: {self.input_names} \n"
            f"output names: {self.output_names} \n"
            f"input buffer names: {self._input_buffer_names} \n"
            f"output buffer names: {self._output_buffer_names} \n"
            f"arg to buffer: {self._arg_to_buffer} \n"
            f"inplace input map: {self._inplace_input_map} \n"
            f">"
        )


@dataclass
class CaptureRecord:
    """Runtime I/O capture for a single kernel invocation."""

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

    def __repr__(self) -> str:
        return (
            f"<CaptureRecord call_idx={self.call_idx} kernel_name={self.kernel_name} \n"
            f"input tensors: {self.input_tensors} \n"
            f"output tensors: {self.output_tensors} \n"
            f"input shapes: {self.input_shapes} \n"
            f"output shapes: {self.output_shapes} \n"
            f"autotuner ref: {self.autotuner_ref} \n"
            f"input indices: {self.input_indices} \n"
            f"output indices: {self.output_indices} \n"
            f"raw args: {self._raw_args} \n"
            f"raw kwargs: {self._raw_kwargs} \n"
            f"input arg names: {self.input_arg_names} \n"
            f">"
        )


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
    shape: list[int] = field(default_factory=list)
    dtype: str = ""
    max_abs_diff: float = 0.0
    mean_abs_diff: float = 0.0
    max_rel_diff: float = 0.0
    status: str = "replaced"  # "replaced" | "kept_runtime"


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


@dataclass
class GraphComparisonResult:
    """Graph-level precision comparison (compiled outputs vs eager outputs)."""

    graph_id: int
    graph_type: str
    status: str = "SKIP"  # PASS / FAIL / SKIP / ERROR
    output_comparisons: list[ComparisonResult] = field(default_factory=list)
    error: str | None = None


@dataclass
class GraphReport:
    """Report for a single computation graph (metadata + kernel reports)."""

    graph_id: int
    graph_name: str | None
    graph_type: str
    kernel_count: int
    annotated_gm_source: str
    kernel_reports: list[KernelReport] = field(default_factory=list)
    graph_comparison: GraphComparisonResult | None = None


@dataclass
class ValidationReport:
    """Complete validation report containing all comparison results."""

    accelerator: str
    timestamp: str
    atol: float
    rtol: float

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
    """Context for a single computation graph partition."""

    def __init__(self, graph_id: int):
        self.graph_id = graph_id
        self.graph_name: str | None = None
        self.kernels: list[KernelInfo] = []
        self.kernel_count: int = 0
        self.graph_module: Any | None = None
        self.example_inputs: list | None = None
        self.real_flat_args: list | None = None
        self.buffer_to_fx_node: dict[str, Any] = {}
        self.buffer_to_value_spec: dict[str, tuple[Any, tuple[int, ...] | None]] = {}
        self._buffer_mapper: Any | None = None

        self.buffer_values: dict[str, torch.Tensor] = {}
        self._primals_input_values: dict[str, torch.Tensor] = {}
        self._buffer_orig_strides: dict[str, tuple[int, ...]] = {}
        self._eager_env: dict | None = None
        self.is_backward: bool = False
        self.is_inference: bool = False
        self.is_dynamic: bool = False
        self.graph_type: str = "forward"  # "forward" | "backward" | "inference"
        self._saved_call_args: list | None = None
        self._compiled_outputs: list[torch.Tensor] | None = None
        self._eager_outputs: list[torch.Tensor] | None = None

    def _reset_eager_state(self):
        """Clear all eager-related state for re-computation (e.g. dynamic shapes)."""
        self.buffer_values.clear()
        self._primals_input_values.clear()
        self._buffer_orig_strides.clear()
        self._eager_env = None

    def add_kernel(self, kernel: KernelInfo):
        self.kernels.append(kernel)
        self.kernel_count += 1

    def __repr__(self) -> str:
        return (
            f"<GraphContext graph_id={self.graph_id} \n"
            # f"kernels: {self.kernels} \n"
            f"kernel_count: {self.kernel_count} \n"
            f"graph_module: {self.graph_module} \n"
            # f"example_inputs: {self.example_inputs} \n"
            # f"real_flat_args: {self.real_flat_args} \n"
            f"buffer_to_fx_node: {self.buffer_to_fx_node} \n"
            f"buffer_to_value_spec: {self.buffer_to_value_spec} \n"
            f"buffer_values: {self.buffer_values} \n"
            f"eager_env: {self._eager_env.keys()} \n"
            f"is_backward: {self.is_backward} \n"
            f"is_inference: {self.is_inference} \n"
            f"graph_type: {self.graph_type} \n"
        )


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

    @property
    def all_kernels(self) -> list[KernelInfo]:
        kernels = []
        for g in self.graphs:
            kernels.extend(g.kernels)
        return kernels


class GlobalContext:
    """Singleton holding mutable state during compilation."""

    session: CompileSession | None = None
    current_graph: GraphContext | None = None
    capture_active: bool = False


_GLOBAL_CTX = GlobalContext()
