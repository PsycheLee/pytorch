from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from enum import IntEnum
from typing import Any, Sequence

import sympy
import torch

from torch._inductor.ir import FixedLayout, TensorBox
from torch._inductor.lowering import empty_strided
from torch._inductor.select_algorithm import autotune_select_algorithm, realize_inputs
from torch._inductor.virtualized import V

from torch_npu._inductor.codegen.catlass.fai_template import add_catlass_fai_choice
from torch_npu._inductor.config import catlass as catlass_config


_EXPLICIT_BACKENDS = {"CATLASS", "CATLASS_FAI"}


class FAIMaskType(IntEnum):
    NO_MASK = 0
    MASK_SPEC = 1
    CAUSAL = 2


@dataclass(frozen=True)
class FAIMatchResult:
    can_use: bool
    fail_reason: str | None
    backend: str
    dtype: str | None = None
    shape: tuple[int, ...] | None = None
    layout_kind: str | None = None
    mask_kind: str | None = None
    score_kind: str | None = None
    mask_type: int | None = None
    score_scale_multiplier: float | None = None


def _as_static_int(value: Any) -> int | None:
    try:
        return int(V.graph.sizevars.evaluate_static_shape(value))
    except Exception:
        try:
            return int(value)
        except Exception:
            return None


def _static_shape(node: TensorBox) -> list[int] | None:
    result = [_as_static_int(dim) for dim in node.get_size()]
    if any(dim is None for dim in result):
        return None
    return [int(dim) for dim in result]


def _static_stride(node: TensorBox) -> list[int] | None:
    result = [_as_static_int(dim) for dim in node.get_stride()]
    if any(dim is None for dim in result):
        return None
    return [int(dim) for dim in result]


def _is_trivial_score_graph(subgraph: Any) -> bool:
    graph = subgraph.graph_module.graph
    nodes = list(graph.nodes)
    placeholders = [node for node in nodes if node.op == "placeholder"]
    outputs = [node for node in nodes if node.op == "output"]
    if len(placeholders) < 1 or len(outputs) != 1:
        return False
    return outputs[0].args[0] == placeholders[0]


def _is_trivial_mask_graph(mask_graph: Any) -> bool:
    graph = mask_graph.graph_module.graph
    nodes = list(graph.nodes)
    placeholders = [node for node in nodes if node.op == "placeholder"]
    outputs = [node for node in nodes if node.op == "output"]
    if len(placeholders) != 4 or len(outputs) != 1:
        return False
    output_val = outputs[0].args[0]
    return getattr(output_val, "target", None) is torch.ops.aten.full.default


def _is_default_scale(scale: Any, head_dim: int) -> bool:
    if scale is None:
        return True
    if isinstance(scale, sympy.Expr):
        scale = V.graph.sizevars.evaluate_expr(scale)
    try:
        return math.isclose(float(scale), 1.0 / math.sqrt(head_dim), rel_tol=1e-6, abs_tol=1e-8)
    except Exception:
        return False


def _catlass_fai_sources_available() -> bool:
    return os.path.exists(
        os.path.join(
            catlass_config.catlass_dir,
            "examples/23_flash_attention_infer/fai_kernel.cpp",
        )
    )


def _diagnostics_enabled() -> bool:
    return os.environ.get("TORCHINDUCTOR_NPU_FLEX_ATTENTION_FAI_LOG", "0") == "1"


def _emit_diagnostic(message: str) -> None:
    if _diagnostics_enabled():
        print(f"[CATLASS_FAI] {message}", file=sys.stderr)


def _dtype_name(query: TensorBox | None) -> str | None:
    if query is None:
        return None
    try:
        return str(query.get_dtype())
    except Exception:
        return None


def _layout_kind(shape: list[int] | None, stride: list[int] | None) -> str | None:
    if shape is None or stride is None or len(shape) != 4 or len(stride) != 4:
        return None
    _, h, s, d = shape
    token_major_inner_stride = [d, h * d, 1]
    contiguous_inner_stride = [s * d, d, 1]
    if stride[1:] == token_major_inner_stride:
        return "token_major"
    if stride[1:] == contiguous_inner_stride:
        return "contiguous"
    return "unsupported"


def _enabled_by_auto(kernel_options: dict[str, Any]) -> bool:
    if str(kernel_options.get("BACKEND", "AUTO")).upper() != "AUTO":
        return False
    return os.environ.get("TORCHINDUCTOR_NPU_FLEX_ATTENTION_CATLASS", "1") == "1"


def _backend(kernel_options: dict[str, Any]) -> str:
    return str(kernel_options.get("BACKEND", "AUTO")).upper()


def _match_result(
    query: TensorBox,
    kernel_options: dict[str, Any],
    can_use: bool,
    fail_reason: str | None,
    *,
    q_shape: list[int] | None = None,
    q_stride: list[int] | None = None,
    mask_kind: str | None = None,
    score_kind: str | None = None,
    mask_type: int | None = None,
    score_scale_multiplier: float | None = None,
) -> FAIMatchResult:
    return FAIMatchResult(
        can_use=can_use,
        fail_reason=fail_reason,
        backend=_backend(kernel_options),
        dtype=_dtype_name(query),
        shape=tuple(q_shape) if q_shape is not None else None,
        layout_kind=_layout_kind(q_shape, q_stride),
        mask_kind=mask_kind,
        score_kind=score_kind,
        mask_type=mask_type,
        score_scale_multiplier=score_scale_multiplier,
    )


def can_use_catlass_fai(
    query: TensorBox,
    key: TensorBox,
    value: TensorBox,
    subgraph: Any,
    mask_graph: Any,
    scale: Any,
    kernel_options: dict[str, Any],
    score_mod_other_buffers: Sequence[Any],
    mask_mod_other_buffers: Sequence[Any],
) -> tuple[bool, str]:
    result = match_catlass_fai(
        query,
        key,
        value,
        subgraph,
        mask_graph,
        scale,
        kernel_options,
        score_mod_other_buffers,
        mask_mod_other_buffers,
    )
    return result.can_use, result.fail_reason or ""


def match_catlass_fai(
    query: TensorBox,
    key: TensorBox,
    value: TensorBox,
    subgraph: Any,
    mask_graph: Any,
    scale: Any,
    kernel_options: dict[str, Any],
    score_mod_other_buffers: Sequence[Any],
    mask_mod_other_buffers: Sequence[Any],
) -> FAIMatchResult:
    q_shape = _static_shape(query)
    q_stride = _static_stride(query)
    if not _catlass_fai_sources_available():
        return _match_result(query, kernel_options, False, "CATLASS FAI example sources are not available under catlass_dir", q_shape=q_shape, q_stride=q_stride)
    if (
        query.get_dtype() != torch.float16
        or key.get_dtype() != torch.float16
        or value.get_dtype() != torch.float16
    ):
        return _match_result(query, kernel_options, False, "only fp16 query/key/value are supported", q_shape=q_shape, q_stride=q_stride)
    if score_mod_other_buffers or mask_mod_other_buffers:
        return _match_result(query, kernel_options, False, "captured score_mod/mask_mod buffers are not supported", q_shape=q_shape, q_stride=q_stride)
    if not _is_trivial_score_graph(subgraph):
        return _match_result(query, kernel_options, False, "score_mod must be the default identity graph", q_shape=q_shape, q_stride=q_stride, score_kind="unsupported")
    if not _is_trivial_mask_graph(mask_graph):
        return _match_result(query, kernel_options, False, "mask_mod/block_mask must be the default no-mask graph", q_shape=q_shape, q_stride=q_stride, mask_kind="unsupported", score_kind="identity")

    k_shape = _static_shape(key)
    v_shape = _static_shape(value)
    k_stride = _static_stride(key)
    v_stride = _static_stride(value)
    if q_shape is None or k_shape is None or v_shape is None:
        return _match_result(query, kernel_options, False, "dynamic q/k/v shapes are not supported", q_shape=q_shape, q_stride=q_stride, mask_kind="no_mask", score_kind="identity")
    if q_stride is None or k_stride is None or v_stride is None:
        return _match_result(query, kernel_options, False, "dynamic q/k/v strides are not supported", q_shape=q_shape, q_stride=q_stride, mask_kind="no_mask", score_kind="identity")
    if len(q_shape) != 4 or len(k_shape) != 4 or len(v_shape) != 4:
        return _match_result(query, kernel_options, False, "q/k/v must be rank-4 [B, H, S, D] tensors", q_shape=q_shape, q_stride=q_stride, mask_kind="no_mask", score_kind="identity")

    bq, hq, sq, dq = q_shape
    bk, hk, sk, dk = k_shape
    bv, hv, sv, dv = v_shape
    if (bq, bk, bv) != (1, 1, 1):
        return _match_result(query, kernel_options, False, "only single-batch inputs are supported", q_shape=q_shape, q_stride=q_stride, mask_kind="no_mask", score_kind="identity")
    if not (hq == hk == hv):
        return _match_result(query, kernel_options, False, "GQA/MQA are not supported; q/k/v head counts must match", q_shape=q_shape, q_stride=q_stride, mask_kind="no_mask", score_kind="identity")
    if not (sq == sk == sv == 128 and dq == dk == dv == 128):
        return _match_result(query, kernel_options, False, "only seq_len=128 and head_dim=128 are supported", q_shape=q_shape, q_stride=q_stride, mask_kind="no_mask", score_kind="identity")
    if not _is_default_scale(scale, dq):
        return _match_result(query, kernel_options, False, "only the default 1/sqrt(head_dim) scale is supported", q_shape=q_shape, q_stride=q_stride, mask_kind="no_mask", score_kind="identity")

    token_major_inner_stride = [dq, hq * dq, 1]
    contiguous_inner_stride = [sq * dq, dq, 1]
    supported_inner_strides = (token_major_inner_stride, contiguous_inner_stride)
    if (
        q_stride[1:] not in supported_inner_strides
        or k_stride[1:] not in supported_inner_strides
        or v_stride[1:] not in supported_inner_strides
    ):
        return (
            _match_result(
                query,
                kernel_options,
                False,
                "q/k/v must be dense fp16 tensors with either standard contiguous "
                f"inner stride {contiguous_inner_stride} or token-major inner stride {token_major_inner_stride}",
                q_shape=q_shape,
                q_stride=q_stride,
                mask_kind="no_mask",
                score_kind="identity",
            )
        )
    return _match_result(query, kernel_options, True, None, q_shape=q_shape, q_stride=q_stride, mask_kind="no_mask", score_kind="identity", mask_type=int(FAIMaskType.NO_MASK), score_scale_multiplier=1.0)


def should_use_catlass_fai(
    query: TensorBox,
    key: TensorBox,
    value: TensorBox,
    subgraph: Any,
    mask_graph: Any,
    scale: Any,
    kernel_options: dict[str, Any],
    score_mod_other_buffers: Sequence[Any],
    mask_mod_other_buffers: Sequence[Any],
) -> bool:
    backend = _backend(kernel_options)
    if backend not in _EXPLICIT_BACKENDS and not _enabled_by_auto(kernel_options):
        return False
    result = match_catlass_fai(
        query,
        key,
        value,
        subgraph,
        mask_graph,
        scale,
        kernel_options,
        score_mod_other_buffers,
        mask_mod_other_buffers,
    )
    if result.can_use:
        _emit_diagnostic(f"selected CATLASS_FAI backend: {result}")
        return True
    _emit_diagnostic(f"CATLASS_FAI fallback/reject: {result.fail_reason}; match={result}")
    if backend in _EXPLICIT_BACKENDS:
        raise RuntimeError(
            f"BACKEND={backend!r} requested but CATLASS FAI cannot be used: {result.fail_reason}"
        )
    return False


def create_catlass_fai_kernel(
    query: TensorBox,
    key: TensorBox,
    value: TensorBox,
) -> tuple[TensorBox, TensorBox]:
    query, key, value = [realize_inputs(node) for node in (query, key, value)]
    b, h, s, d = _static_shape(query)  # type: ignore[misc]
    out_stride = [h * s * d, d, h * d, 1]
    layout = FixedLayout(
        query.get_device(),
        query.get_dtype(),
        [b, h, s, d],
        stride=out_stride,
    )
    choices: list[Any] = []
    add_catlass_fai_choice(choices, [query, key, value], layout)
    out = autotune_select_algorithm(
        "flex_attention_catlass_fai", choices, [query, key, value], layout
    )
    logsumexp = empty_strided([b, h, s], None, dtype=torch.float32, device=query.get_device())
    return out, logsumexp
