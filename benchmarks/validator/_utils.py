"""Shared utility functions for the validator package."""

from __future__ import annotations

import os

import torch


def is_debug() -> bool:
    return os.environ.get("VALIDATOR_DEBUG", "0") in ("1", "true", "True", "yes")


def dbg(*args, **kwargs):
    if is_debug():
        print("[DEBUG]", *args, **kwargs)


def tensor_summary(t: torch.Tensor) -> str:
    try:
        tf = t.float()
        return (
            f"shape={list(t.shape)}, dtype={t.dtype}, device={t.device}, "
            f"numel={t.numel()}, "
            f"min={tf.min().item():.6e}, max={tf.max().item():.6e}, "
            f"mean={tf.mean().item():.6e}"
        )
    except Exception:
        return f"shape={list(t.shape)}, dtype={t.dtype}, device={t.device}"


def env_flag(name: str, default: bool = False) -> bool:
    val = os.environ.get(name)
    if val is None:
        return default
    return val in ("1", "true", "True", "yes", "on", "ON")
