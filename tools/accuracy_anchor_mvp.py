from __future__ import annotations

import contextlib
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import torch
import torch.fx
import torch.fx.traceback


ANCHOR_META_KEY = "accuracy_anchor"
CUSTOM_ANCHOR_KEY = "accuracy_anchor_id"


@dataclass
class AnchorInfo:
    id: int
    name: str
    op: str
    target: str


@dataclass
class AnchorStats:
    dynamo_anchor_count: int = 0
    aot_forward_anchor_count: int = 0
    survived_anchor_count: int = 0
    duplicate_anchor_ids: list[int] = field(default_factory=list)


@dataclass
class AnchorComparison:
    anchor_id: int
    ok: bool
    reason: str = ""
    max_abs: float = 0.0
    max_rel: float = 0.0
    dynamo_node: str = ""
    aot_node: str = ""
    target: str = ""


@dataclass
class AnchorReport:
    stats: AnchorStats = field(default_factory=AnchorStats)
    comparisons: list[AnchorComparison] = field(default_factory=list)
    dynamo_graphs: list[torch.fx.GraphModule] = field(default_factory=list)
    aot_forward_graphs: list[torch.fx.GraphModule] = field(default_factory=list)
    aot_backward_graphs: list[torch.fx.GraphModule] = field(default_factory=list)

    @property
    def failed(self) -> list[AnchorComparison]:
        return [cmp for cmp in self.comparisons if not cmp.ok]


class RecordingInterpreter(torch.fx.Interpreter):
    def __init__(
        self, gm: torch.fx.GraphModule, store: dict[int, Any], *, clone_to_cpu: bool
    ) -> None:
        super().__init__(gm)
        self.store = store
        self.clone_to_cpu = clone_to_cpu

    def run_node(self, node: torch.fx.Node) -> Any:
        result = super().run_node(node)
        anchor = get_anchor_meta(node)
        if anchor is not None:
            cloned = clone_recordable_value(result, clone_to_cpu=self.clone_to_cpu)
            if cloned is not None:
                self.store[anchor["id"]] = cloned
        return result


class AnchorAotEagerBackend:
    """A small aot_eager-like backend for anchor survival experiments.

    This backend is intentionally narrow.  It tags Dynamo forward FX nodes,
    captures AOTAutograd's forward graph, records outputs for anchors that
    survive into that graph, and compares them with a Dynamo-GM baseline.
    """

    def __init__(
        self,
        *,
        rtol: float = 1e-4,
        atol: float = 1e-5,
        clone_to_cpu: bool = True,
        record_backward_graph: bool = True,
        force_interpreter_for_aot: bool = True,
    ) -> None:
        self.rtol = rtol
        self.atol = atol
        self.clone_to_cpu = clone_to_cpu
        self.record_backward_graph = record_backward_graph
        self.force_interpreter_for_aot = force_interpreter_for_aot
        self.reports: list[AnchorReport] = []
        self.last_report: Optional[AnchorReport] = None

    def __call__(
        self, gm: torch.fx.GraphModule, example_inputs: list[Any], **kwargs: Any
    ) -> Callable[..., Any]:
        if kwargs:
            # Keep the backend permissive across PyTorch versions.
            pass

        assign_anchor_ids(gm)
        report = AnchorReport(dynamo_graphs=[gm])
        self.reports.append(report)
        report.stats.dynamo_anchor_count = count_anchors(gm)

        dynamo_anchor_nodes = anchor_nodes_by_id(gm)
        aot_store: dict[int, Any] = {}

        def fw_compiler(
            aot_fw_gm: torch.fx.GraphModule, aot_example_inputs: list[Any]
        ) -> Callable[..., Any]:
            report.aot_forward_graphs.append(aot_fw_gm)
            aot_anchor_nodes = anchor_nodes_by_id(aot_fw_gm)
            duplicates = duplicate_anchor_ids(aot_fw_gm)
            survived = sorted(set(dynamo_anchor_nodes) & set(aot_anchor_nodes))

            report.stats.aot_forward_anchor_count = count_anchors(aot_fw_gm)
            report.stats.survived_anchor_count = len(survived)
            report.stats.duplicate_anchor_ids = duplicates

            return make_recording_boxed_call(
                aot_fw_gm, aot_store, clone_to_cpu=self.clone_to_cpu
            )

        def bw_compiler(
            aot_bw_gm: torch.fx.GraphModule, aot_example_inputs: list[Any]
        ) -> Callable[..., Any]:
            if self.record_backward_graph:
                report.aot_backward_graphs.append(aot_bw_gm)
            return make_recording_boxed_call(
                aot_bw_gm, {}, clone_to_cpu=self.clone_to_cpu
            )

        with maybe_force_interpreter_forward(gm, self.force_interpreter_for_aot):
            compiled = make_aot_eager_callable(
                gm,
                example_inputs,
                fw_compiler=fw_compiler,
                bw_compiler=bw_compiler,
            )

        def wrapped(*args: Any) -> Any:
            dynamo_store: dict[int, Any] = {}
            with preserve_grad_mode():
                RecordingInterpreter(
                    gm, dynamo_store, clone_to_cpu=self.clone_to_cpu
                ).run(*args)

            aot_store.clear()
            out = compiled(*args)

            compare_anchor_stores(
                report,
                dynamo_store,
                aot_store,
                dynamo_anchor_nodes,
                anchor_nodes_by_id(report.aot_forward_graphs[-1])
                if report.aot_forward_graphs
                else {},
                rtol=self.rtol,
                atol=self.atol,
            )
            self.last_report = report
            return out

        return wrapped


def assign_anchor_ids(gm: torch.fx.GraphModule) -> None:
    next_id = 0
    for node in gm.graph.nodes:
        if not should_anchor_node(node):
            continue
        info = {
            "id": next_id,
            "name": node.name,
            "op": node.op,
            "target": str(node.target),
        }
        node.meta[ANCHOR_META_KEY] = info
        node.meta.setdefault("custom", {})[CUSTOM_ANCHOR_KEY] = next_id
        next_id += 1


def should_anchor_node(node: torch.fx.Node) -> bool:
    if node.op not in {"call_function", "call_method", "call_module"}:
        return False
    target = str(node.target)
    # These are often shape/control helpers; keep the MVP focused on tensor math.
    noisy_fragments = ("sym_size", "sym_stride", "size", "numel")
    return not any(fragment in target for fragment in noisy_fragments)


def count_anchors(gm: torch.fx.GraphModule) -> int:
    return sum(1 for node in gm.graph.nodes if get_anchor_meta(node) is not None)


def anchor_nodes_by_id(gm: torch.fx.GraphModule) -> dict[int, torch.fx.Node]:
    result: dict[int, torch.fx.Node] = {}
    for node in gm.graph.nodes:
        anchor = get_anchor_meta(node)
        if anchor is not None:
            result[int(anchor["id"])] = node
    return result


def duplicate_anchor_ids(gm: torch.fx.GraphModule) -> list[int]:
    seen: set[int] = set()
    duplicates: set[int] = set()
    for node in gm.graph.nodes:
        anchor = get_anchor_meta(node)
        if anchor is None:
            continue
        anchor_id = int(anchor["id"])
        if anchor_id in seen:
            duplicates.add(anchor_id)
        seen.add(anchor_id)
    return sorted(duplicates)


def get_anchor_meta(node: torch.fx.Node) -> Optional[dict[str, Any]]:
    anchor = node.meta.get(ANCHOR_META_KEY)
    if anchor is not None:
        return anchor

    custom = node.meta.get("custom")
    if isinstance(custom, dict) and CUSTOM_ANCHOR_KEY in custom:
        return {
            "id": int(custom[CUSTOM_ANCHOR_KEY]),
            "name": node.name,
            "op": node.op,
            "target": str(node.target),
        }
    return None


def make_aot_eager_callable(
    gm: torch.fx.GraphModule,
    example_inputs: list[Any],
    *,
    fw_compiler: Callable[..., Callable[..., Any]],
    bw_compiler: Callable[..., Callable[..., Any]],
) -> Callable[..., Any]:
    from torch._dynamo.backends.common import aot_autograd
    from torch._functorch.partitioners import min_cut_rematerialization_partition

    return aot_autograd(
        fw_compiler=fw_compiler,
        bw_compiler=bw_compiler,
        partition_fn=min_cut_rematerialization_partition,
        keep_inference_input_mutations=True,
    )(gm, example_inputs)


@contextlib.contextmanager
def maybe_force_interpreter_forward(
    gm: torch.fx.GraphModule, enabled: bool
) -> Any:
    if not enabled:
        yield
        return

    original_forward = gm.forward

    def meta_preserving_forward(*args: Any, **kwargs: Any) -> Any:
        if kwargs:
            raise RuntimeError(
                "Anchor MVP meta-preserving forward currently expects flat positional args."
            )
        with torch.fx.traceback.preserve_node_meta():
            return torch.fx.Interpreter(gm).run(*args)

    gm.forward = meta_preserving_forward  # type: ignore[method-assign]
    try:
        yield
    finally:
        gm.forward = original_forward  # type: ignore[method-assign]


def make_recording_boxed_call(
    gm: torch.fx.GraphModule, store: dict[int, Any], *, clone_to_cpu: bool
) -> Callable[..., Any]:
    try:
        from torch.fx.graph import _BoxedCodeGen

        gm.graph.set_codegen(_BoxedCodeGen())
        gm.recompile()

        def run(args: list[Any]) -> Any:
            return RecordingInterpreter(gm, store, clone_to_cpu=clone_to_cpu).run(*args)

        run._boxed_call = True  # type: ignore[attr-defined]
        return run
    except Exception:
        # Fallback for older versions or unusual FX codegen behavior.
        def run_unboxed(*args: Any) -> Any:
            return RecordingInterpreter(gm, store, clone_to_cpu=clone_to_cpu).run(*args)

        return run_unboxed


def clone_recordable_value(value: Any, *, clone_to_cpu: bool) -> Any:
    if isinstance(value, torch.Tensor):
        t = value.detach()
        if t.is_sparse:
            t = t.coalesce()
        if clone_to_cpu:
            t = t.cpu()
        return t.clone()
    if isinstance(value, list):
        cloned = [clone_recordable_value(x, clone_to_cpu=clone_to_cpu) for x in value]
        if all(x is None for x in cloned):
            return None
        return cloned
    if isinstance(value, tuple):
        cloned = [clone_recordable_value(x, clone_to_cpu=clone_to_cpu) for x in value]
        if all(x is None for x in cloned):
            return None
        return tuple(cloned)
    if isinstance(value, dict):
        cloned_dict = {}
        for k, v in value.items():
            cloned = clone_recordable_value(v, clone_to_cpu=clone_to_cpu)
            if cloned is not None:
                cloned_dict[k] = cloned
        return cloned_dict or None
    return None


def compare_anchor_stores(
    report: AnchorReport,
    dynamo_store: dict[int, Any],
    aot_store: dict[int, Any],
    dynamo_anchor_nodes: dict[int, torch.fx.Node],
    aot_anchor_nodes: dict[int, torch.fx.Node],
    *,
    rtol: float,
    atol: float,
) -> None:
    report.comparisons.clear()
    valid_ids = sorted(set(dynamo_store) & set(aot_store))
    duplicate_ids = set(report.stats.duplicate_anchor_ids)
    for anchor_id in valid_ids:
        if anchor_id in duplicate_ids:
            continue
        cmp = compare_values(
            anchor_id, dynamo_store[anchor_id], aot_store[anchor_id], rtol, atol
        )
        dyn_node = dynamo_anchor_nodes.get(anchor_id)
        aot_node = aot_anchor_nodes.get(anchor_id)
        if dyn_node is not None:
            cmp.dynamo_node = dyn_node.name
            cmp.target = str(dyn_node.target)
        if aot_node is not None:
            cmp.aot_node = aot_node.name
        report.comparisons.append(cmp)


def compare_values(
    anchor_id: int, expected: Any, actual: Any, rtol: float, atol: float
) -> AnchorComparison:
    tensors_expected = flatten_tensors(expected)
    tensors_actual = flatten_tensors(actual)
    if len(tensors_expected) != len(tensors_actual):
        return AnchorComparison(
            anchor_id=anchor_id,
            ok=False,
            reason=f"tensor_count_mismatch:{len(tensors_expected)}!={len(tensors_actual)}",
        )

    max_abs = 0.0
    max_rel = 0.0
    for exp, act in zip(tensors_expected, tensors_actual):
        if exp.shape != act.shape:
            return AnchorComparison(
                anchor_id=anchor_id,
                ok=False,
                reason=f"shape_mismatch:{tuple(exp.shape)}!={tuple(act.shape)}",
            )
        if exp.dtype != act.dtype:
            return AnchorComparison(
                anchor_id=anchor_id,
                ok=False,
                reason=f"dtype_mismatch:{exp.dtype}!={act.dtype}",
            )

        if exp.numel() == 0:
            continue
        if exp.is_floating_point() or exp.is_complex():
            diff = (exp - act).abs()
            denom = exp.abs().clamp_min(torch.finfo(exp.real.dtype).eps)
            rel = diff / denom
            max_abs = max(max_abs, float(diff.max().item()))
            max_rel = max(max_rel, float(rel.max().item()))
            if not torch.allclose(exp, act, rtol=rtol, atol=atol, equal_nan=True):
                return AnchorComparison(
                    anchor_id=anchor_id,
                    ok=False,
                    reason="not_allclose",
                    max_abs=max_abs,
                    max_rel=max_rel,
                )
        else:
            equal = torch.equal(exp, act)
            if not equal:
                return AnchorComparison(
                    anchor_id=anchor_id,
                    ok=False,
                    reason="not_equal",
                )

    return AnchorComparison(
        anchor_id=anchor_id,
        ok=True,
        reason="ok",
        max_abs=max_abs,
        max_rel=max_rel,
    )


def flatten_tensors(value: Any) -> list[torch.Tensor]:
    if isinstance(value, torch.Tensor):
        return [value]
    if isinstance(value, (list, tuple)):
        result: list[torch.Tensor] = []
        for item in value:
            result.extend(flatten_tensors(item))
        return result
    if isinstance(value, dict):
        result = []
        for key in value:
            result.extend(flatten_tensors(value[key]))
        return result
    return []


@contextlib.contextmanager
def preserve_grad_mode() -> Any:
    enabled = torch.is_grad_enabled()
    try:
        yield
    finally:
        torch.set_grad_enabled(enabled)


def format_report(report: AnchorReport) -> str:
    lines = [
        "Anchor AOT eager MVP report",
        f"  dynamo anchors: {report.stats.dynamo_anchor_count}",
        f"  aot forward anchors: {report.stats.aot_forward_anchor_count}",
        f"  survived anchors: {report.stats.survived_anchor_count}",
        f"  duplicate anchors: {report.stats.duplicate_anchor_ids}",
        f"  compared anchors: {len(report.comparisons)}",
        f"  failed anchors: {len(report.failed)}",
    ]
    for cmp in report.failed[:20]:
        lines.append(
            "  FAIL "
            f"id={cmp.anchor_id} dyn={cmp.dynamo_node} aot={cmp.aot_node} "
            f"target={cmp.target} reason={cmp.reason} "
            f"max_abs={cmp.max_abs:.6g} max_rel={cmp.max_rel:.6g}"
        )
    return "\n".join(lines)


def make_backend(**kwargs: Any) -> AnchorAotEagerBackend:
    return AnchorAotEagerBackend(**kwargs)
