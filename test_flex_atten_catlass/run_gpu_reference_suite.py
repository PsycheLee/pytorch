"""GPU reference suite for comparing PyTorch SDPA and FlexAttention.

This script is intended for CUDA machines. It does not exercise CATLASS/NPU;
it gives a reproducible GPU-side baseline for the same shape matrix used by the
NPU MVP tests.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention


@dataclass
class Result:
    name: str
    status: str
    max_abs_diff: float | None = None
    mean_abs_diff: float | None = None
    median_ms: float | None = None
    mean_ms: float | None = None
    message: str = ""


def synchronize() -> None:
    torch.cuda.synchronize()


def bench(fn: Callable[[], torch.Tensor], warmup: int, repeat: int) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    synchronize()
    samples = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        synchronize()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples), statistics.mean(samples)


def compare(name: str, actual: torch.Tensor, expected: torch.Tensor) -> Result:
    diff = (actual - expected).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    try:
        torch.testing.assert_close(actual, expected, atol=5e-2, rtol=5e-2)
    except Exception as exc:
        return Result(name, "FAIL", max_abs, mean_abs, message=repr(exc))
    return Result(name, "PASS", max_abs, mean_abs)


def causal_mask(_b, _h, q_idx, kv_idx):
    return q_idx >= kv_idx


def scaled_score(score, _b, _h, _q_idx, _kv_idx):
    return score * 0.5


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--output", type=Path, default=Path("gpu_reference_results.json"))
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA is not available")

    torch.manual_seed(0)
    device = "cuda"
    dtype = torch.float16
    q = torch.randn(1, 8, 128, 128, device=device, dtype=dtype)
    k = torch.randn(1, 8, 128, 128, device=device, dtype=dtype)
    v = torch.randn(1, 8, 128, 128, device=device, dtype=dtype)

    compiled_flex = torch.compile(lambda a, b, c: flex_attention(a, b, c), fullgraph=True, dynamic=False)
    sdpa = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    flex = compiled_flex(q, k, v)
    synchronize()

    results = [compare("compiled_flex_vs_sdpa_no_mask", flex, sdpa)]

    block_mask = create_block_mask(causal_mask, 1, 8, 128, 128, device=device)
    compiled_causal = torch.compile(
        lambda a, b, c: flex_attention(a, b, c, block_mask=block_mask),
        fullgraph=True,
        dynamic=False,
    )
    causal_flex = compiled_causal(q, k, v)
    causal_sdpa = torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
    synchronize()
    results.append(compare("compiled_flex_vs_sdpa_causal", causal_flex, causal_sdpa))

    compiled_score = torch.compile(
        lambda a, b, c: flex_attention(a, b, c, score_mod=scaled_score),
        fullgraph=True,
        dynamic=False,
    )
    score_out = compiled_score(q, k, v)
    synchronize()
    results.append(Result("compiled_flex_score_mod_smoke", "PASS", message=f"shape={tuple(score_out.shape)}"))

    perf = []
    for name, fn in [
        ("sdpa_no_mask", lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v)),
        ("compiled_flex_no_mask", lambda: compiled_flex(q, k, v)),
        ("compiled_flex_causal", lambda: compiled_causal(q, k, v)),
    ]:
        median_ms, mean_ms = bench(fn, args.warmup, args.repeat)
        perf.append(Result(name, "PASS", median_ms=median_ms, mean_ms=mean_ms))

    payload = {
        "env": {"torch": torch.__version__, "device": torch.cuda.get_device_name(0)},
        "correctness": [asdict(r) for r in results],
        "performance": [asdict(r) for r in perf],
    }
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True))
    print(json.dumps(payload, indent=2, sort_keys=True))
    if any(r.status != "PASS" for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
