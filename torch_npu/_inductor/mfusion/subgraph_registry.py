import itertools
import logging
import threading
import weakref
from dataclasses import dataclass
from typing import Optional, Iterable

import torch.fx

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Payload:
    fx_gm: torch.fx.GraphModule
    mlir: str
    is_dynamic: bool
    torch_name: Optional[str] = None
    full_op_name: Optional[str] = None


class _Entry:
    __slots__ = ("payload", "token_ids")

    def __init__(self, payload: Payload, token_ids: set[int]) -> None:
        self.payload = payload
        self.token_ids = token_ids


class Token:
    __slots__ = ("_name", "_token_id", "_closed")

    def __init__(self, name: str, token_id: int) -> None:
        self._name = name
        self._token_id = token_id
        self._closed = False

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        _unregister(self._name, self._token_id)

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


_registry: dict[str, _Entry] = {}
_lock = threading.RLock()
_token_counter = itertools.count(1)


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


def _payload_matches(a: Payload, b: Payload) -> bool:
    return (
        a.fx_gm is b.fx_gm
        and a.mlir == b.mlir
        and a.is_dynamic == b.is_dynamic
    )


def register(name: str, payload: Payload) -> Token:
    _validate_name(name)
    _validate_payload(payload)
    with _lock:
        entry = _registry.get(name)
        if entry is None:
            entry = _Entry(payload=payload, token_ids=set())
            _registry[name] = entry
        else:
            # todo: should not have same graph name
            if not _payload_matches(entry.payload, payload):
                raise RuntimeError(
                    "mfusion subgraph_name collision: "
                    f"{name!r} already registered with different payload"
                )
        token_id = next(_token_counter)
        entry.token_ids.add(token_id)
    return Token(name, token_id)


def get(name: str) -> Payload:
    _validate_name(name)
    with _lock:
        entry = _registry.get(name)
        if entry is None:
            raise KeyError(f"mfusion payload not found for subgraph_name: {name!r}")
        return entry.payload


def print_registry() -> None:
    with _lock:
        for name, entry in _registry.items():
            logger.warning('subgraph_name: %s, payload: %s', name, entry.payload)


def _unregister(name: str, token_id: int) -> None:
    with _lock:
        entry = _registry.get(name)
        if entry is None:
            return
        entry.token_ids.discard(token_id)
        if not entry.token_ids:
            logger.warning("unregister subgraph_name: %s", name)
            _registry.pop(name, None)


def _close_tokens(tokens: Iterable[Token]) -> None:
    for token in list(tokens):
        try:
            token.close()
        except Exception as exc:
            logger.warning("failed to close mfusion registry token: %s", exc)


def attach_tokens(owner: object, tokens: Iterable[Token]) -> None:
    tokens = list(tokens)
    if not tokens:
        return
    owner_tokens = getattr(owner, "_mfusion_subgraph_registry_tokens", None)
    if owner_tokens is None:
        owner_tokens = []
        setattr(owner, "_mfusion_subgraph_registry_tokens", owner_tokens)
    owner_tokens.extend(tokens)
    if getattr(owner, "_mfusion_subgraph_registry_finalizer", None) is None:
        finalizer = weakref.finalize(owner, _close_tokens, owner_tokens)
        setattr(owner, "_mfusion_subgraph_registry_finalizer", finalizer)


def pop_owner_tokens(owner: object) -> list[Token]:
    tokens = getattr(owner, "_mfusion_subgraph_registry_tokens", None)
    if tokens is None:
        return []
    finalizer = getattr(owner, "_mfusion_subgraph_registry_finalizer", None)
    if finalizer is not None:
        try:
            finalizer.detach()
        except Exception:
            pass
        try:
            delattr(owner, "_mfusion_subgraph_registry_finalizer")
        except Exception:
            pass
    try:
        delattr(owner, "_mfusion_subgraph_registry_tokens")
    except Exception:
        pass
    return list(tokens)
