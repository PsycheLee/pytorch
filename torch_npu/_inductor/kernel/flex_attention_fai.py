from __future__ import annotations

import math
import os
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


def _enabled_by_auto(kernel_options: dict[str, Any]) -> bool:
    if str(kernel_options.get("BACKEND", "AUTO")).upper() != "AUTO":
        return False
    return os.environ.get("TORCHINDUCTOR_NPU_FLEX_ATTENTION_CATLASS", "1") == "1"


def _backend(kernel_options: dict[str, Any]) -> str:
    return str(kernel_options.get("BACKEND", "AUTO")).upper()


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
    if not _catlass_fai_sources_available():
        return False, "CATLASS FAI example sources are not available under catlass_dir"
    if (
        query.get_dtype() != torch.float16
        or key.get_dtype() != torch.float16
        or value.get_dtype() != torch.float16
    ):
        return False, "only fp16 query/key/value are supported"
    if score_mod_other_buffers or mask_mod_other_buffers:
        return False, "captured score_mod/mask_mod buffers are not supported"
    if not _is_trivial_score_graph(subgraph):
        return False, "score_mod must be the default identity graph"
    if not _is_trivial_mask_graph(mask_graph):
        return False, "mask_mod/block_mask must be the default no-mask graph"

    q_shape = _static_shape(query)
    k_shape = _static_shape(key)
    v_shape = _static_shape(value)
    q_stride = _static_stride(query)
    k_stride = _static_stride(key)
    v_stride = _static_stride(value)
    if q_shape is None or k_shape is None or v_shape is None:
        return False, "dynamic q/k/v shapes are not supported"
    if q_stride is None or k_stride is None or v_stride is None:
        return False, "dynamic q/k/v strides are not supported"
    if len(q_shape) != 4 or len(k_shape) != 4 or len(v_shape) != 4:
        return False, "q/k/v must be rank-4 [B, H, S, D] tensors"

    bq, hq, sq, dq = q_shape
    bk, hk, sk, dk = k_shape
    bv, hv, sv, dv = v_shape
    if (bq, bk, bv) != (1, 1, 1):
        return False, "only single-batch inputs are supported"
    if not (hq == hk == hv):
        return False, "GQA/MQA are not supported; q/k/v head counts must match"
    if not (sq == sk == sv == 128 and dq == dk == dv == 128):
        return False, "only seq_len=128 and head_dim=128 are supported"
    if not _is_default_scale(scale, dq):
        return False, "only the default 1/sqrt(head_dim) scale is supported"

    token_major_inner_stride = [dq, hq * dq, 1]
    contiguous_inner_stride = [sq * dq, dq, 1]
    supported_inner_strides = (token_major_inner_stride, contiguous_inner_stride)
    if (
        q_stride[1:] not in supported_inner_strides
        or k_stride[1:] not in supported_inner_strides
        or v_stride[1:] not in supported_inner_strides
    ):
        return (
            False,
            "q/k/v must be dense fp16 tensors with either standard contiguous "
            f"inner stride {contiguous_inner_stride} or token-major inner stride {token_major_inner_stride}",
        )
    return True, ""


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
    can_use, reason = can_use_catlass_fai(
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
    if can_use:
        return True
    if backend in _EXPLICIT_BACKENDS:
        raise RuntimeError(
            f"BACKEND={backend!r} requested but CATLASS FAI MVP cannot be used: {reason}"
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
