import logging
import os
import threading
from dataclasses import dataclass
from typing import Optional

import torch.fx

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Payload:
    fx_gm: torch.fx.GraphModule
    mlir: str
    is_dynamic: bool
    torch_name: Optional[str] = None
    full_op_name: Optional[str] = None


_registry: dict[str, Payload] = {}
_lock = threading.RLock()
_name_counter = 0


def _registry_trace_enabled() -> bool:
    return os.getenv("TORCH_NPU_MFUSION_REGISTRY_TRACE", "0") == "1"


def _payload_brief(payload: Payload) -> str:
    return (
        f"fx_gm_id=0x{id(payload.fx_gm):x}, "
        f"is_dynamic={payload.is_dynamic}, mlir_len={len(payload.mlir)}"
    )


def _trace(action: str, name: str, payload: Optional[Payload] = None) -> None:
    if not _registry_trace_enabled():
        return
    tid = threading.get_ident()
    if payload is None:
        logger.info(
            "[mfusion_registry] action=%s name=%s tid=%s size=%s",
            action,
            name,
            tid,
            len(_registry),
        )
    else:
        logger.info(
            "[mfusion_registry] action=%s name=%s tid=%s size=%s %s",
            action,
            name,
            tid,
            len(_registry),
            _payload_brief(payload),
        )


def _validate_name(name: str) -> None:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"invalid subgraph_name: {name!r}")


def _validate_payload(payload: Payload) -> None:
    if not isinstance(payload.fx_gm, torch.fx.GraphModule):
        raise TypeError("payload.fx_gm must be torch.fx.GraphModule")
    if not isinstance(payload.mlir, str) or not payload.mlir.strip():
        raise ValueError("payload.mlir must be a non-empty string")
    if not isinstance(payload.is_dynamic, bool):
        raise TypeError("payload.is_dynamic must be bool")


def register(name: str, payload: Payload) -> str:
    global _name_counter
    _validate_name(name)
    _validate_payload(payload)
    with _lock:
        # Make key unique across concurrent/overlapping compilations while preserving
        # readability of the original subgraph name.
        unique_name = name
        if unique_name in _registry:
            _name_counter += 1
            unique_name = f"{name}__mfusion_{_name_counter}"
            logger.warning(
                "mfusion subgraph_name collision: base=%s -> unique=%s", name, unique_name
            )
            _trace("collision", unique_name, payload)
        _registry[unique_name] = payload
        _trace("register", unique_name, payload)
        return unique_name


def get(name: str) -> Payload:
    _validate_name(name)
    with _lock:
        payload = _registry.get(name)
        if payload is None:
            _trace("get_miss", name)
            raise KeyError(f"mfusion payload not found for subgraph_name: {name!r}")
        _trace("get_hit", name, payload)
        return payload


def pop(name: str) -> Payload:
    _validate_name(name)
    with _lock:
        payload = _registry.pop(name, None)
        if payload is None:
            _trace("pop_miss", name)
            raise KeyError(f"mfusion payload not found for subgraph_name: {name!r}")
        _trace("pop", name, payload)
        logger.debug("pop subgraph_name: %s", name)
        return payload


def print_registry() -> None:
    with _lock:
        for name, payload in _registry.items():
            logger.debug('subgraph_name: %s, payload: %s', name, payload)
