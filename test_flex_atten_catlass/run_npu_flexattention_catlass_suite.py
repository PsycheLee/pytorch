"""NPU correctness and performance suite for FlexAttention -> CATLASS FAI MVP.

Expected runtime environment inside flexatten-910b:v1:

    source /home/miniconda3/Ascend/cann-8.5.0/set_env.sh
    cd /tmp
    PYTHONPATH=/tmp/flexatten_pydeps:/home/whzhang/pytorch-flexatten/build/packages \
    TORCHINDUCTOR_NPU_CATLASS_DIR=/home/whzhang/catlass-flexatten \
    python3.11 /home/whzhang/pytorch-flexatten/test_flex_atten_catlass/run_npu_flexattention_catlass_suite.py --all

The script does not install packages or mutate the host environment.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

os.environ.setdefault("TORCHINDUCTOR_NPU_CATLASS_DIR", "/home/whzhang/catlass-flexatten")

import torch
import torch_npu  # noqa: F401
from torch.nn.attention.flex_attention import flex_attention


@dataclass
class CaseResult:
    name: str
    status: str
    max_abs_diff: float | None = None
    mean_abs_diff: float | None = None
    atol: float | None = None
    rtol: float | None = None
    message: str = ""


@dataclass
class BenchResult:
    name: str
    status: str
    median_ms: float | None = None
    mean_ms: float | None = None
    min_ms: float | None = None
    message: str = ""


BATCH = 1
SEQ = 128
HEAD_DIM = 128
DTYPE = torch.float16
DEVICE = "npu"


def synchronize() -> None:
    torch.npu.synchronize()


def make_inputs(heads: int, layout: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if layout == "contiguous":
        return tuple(
            torch.randn(BATCH, heads, SEQ, HEAD_DIM, device=DEVICE, dtype=DTYPE)
            for _ in range(3)
        )  # type: ignore[return-value]
    if layout == "token_major":
        tensors = []
        expected_inner_stride = (HEAD_DIM, heads * HEAD_DIM, 1)
        for _ in range(3):
            base = torch.randn(SEQ, heads, HEAD_DIM, device=DEVICE, dtype=DTYPE)
            view = base.permute(1, 0, 2).unsqueeze(0)
            assert view.stride()[1:] == expected_inner_stride, (view.stride(), expected_inner_stride)
            tensors.append(view)
        return tuple(tensors)  # type: ignore[return-value]
    raise ValueError(f"unknown layout: {layout}")


def eager_sdpa(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return torch.nn.functional.scaled_dot_product_attention(q, k, v)


def compiled_flex(backend: str) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]:
    def fn(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        return flex_attention(q, k, v, kernel_options={"BACKEND": backend})

    return torch.compile(fn, fullgraph=True, dynamic=False)


def summarize_exception(exc: Exception, limit: int = 1200) -> str:
    message = repr(exc)
    return message if len(message) <= limit else message[:limit] + "..."


def assert_close_case(name: str, actual: torch.Tensor, expected: torch.Tensor) -> CaseResult:
    synchronize()
    diff = (actual - expected).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    atol = 5e-2
    rtol = 5e-2
    try:
        torch.testing.assert_close(actual, expected, atol=atol, rtol=rtol)
    except Exception as exc:
        return CaseResult(name, "FAIL", max_abs, mean_abs, atol, rtol, repr(exc))
    return CaseResult(name, "PASS", max_abs, mean_abs, atol, rtol)


def correctness_cases() -> list[CaseResult]:
    results: list[CaseResult] = []
    for layout in ("contiguous", "token_major"):
        q, k, v = make_inputs(heads=8, layout=layout)
        ref = eager_sdpa(q, k, v)
        synchronize()

        try:
            catlass = compiled_flex("CATLASS_FAI")(q, k, v)
        except Exception as exc:
            results.append(CaseResult(f"catlass_fai_vs_sdpa_{layout}", "FAIL", message=summarize_exception(exc)))
        else:
            results.append(assert_close_case(f"catlass_fai_vs_sdpa_{layout}", catlass, ref))

        try:
            triton = compiled_flex("TRITON")(q, k, v)
        except Exception as exc:
            results.append(CaseResult(f"triton_vs_sdpa_{layout}", "UNSUPPORTED", message=summarize_exception(exc)))
        else:
            results.append(assert_close_case(f"triton_vs_sdpa_{layout}", triton, ref))

    # Guard behavior: unsupported D=64 must fail when CATLASS_FAI is requested.
    q = torch.randn(1, 8, 128, 64, device=DEVICE, dtype=DTYPE)
    k = torch.randn(1, 8, 128, 64, device=DEVICE, dtype=DTYPE)
    v = torch.randn(1, 8, 128, 64, device=DEVICE, dtype=DTYPE)
    try:
        compiled_flex("CATLASS_FAI")(q, k, v)
        synchronize()
    except Exception as exc:
        results.append(CaseResult("catlass_guard_rejects_head_dim_64", "PASS", message=summarize_exception(exc, limit=400)))
    else:
        results.append(CaseResult("catlass_guard_rejects_head_dim_64", "FAIL", message="expected RuntimeError"))
    return results


def time_ms(fn: Callable[[], torch.Tensor], warmup: int, repeat: int) -> BenchResult:
    for _ in range(warmup):
        fn()
    synchronize()
    samples = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        synchronize()
        samples.append((time.perf_counter() - t0) * 1000.0)
    return BenchResult(
        name="",
        status="PASS",
        median_ms=statistics.median(samples),
        mean_ms=statistics.mean(samples),
        min_ms=min(samples),
    )


def benchmark_cases(warmup: int, repeat: int) -> list[BenchResult]:
    q, k, v = make_inputs(heads=8, layout="contiguous")
    compiled_catlass = compiled_flex("CATLASS_FAI")
    compiled_triton = compiled_flex("TRITON")

    benches: list[tuple[str, Callable[[], torch.Tensor], bool]] = [
        ("eager_sdpa", lambda: eager_sdpa(q, k, v), False),
        ("compiled_flex_triton", lambda: compiled_triton(q, k, v), True),
        ("compiled_flex_catlass_fai", lambda: compiled_catlass(q, k, v), False),
    ]
    results: list[BenchResult] = []
    for name, fn, allow_unsupported in benches:
        try:
            result = time_ms(fn, warmup, repeat)
            result.name = name
        except Exception as exc:
            status = "UNSUPPORTED" if allow_unsupported else "FAIL"
            result = BenchResult(name=name, status=status, message=summarize_exception(exc))
        results.append(result)
    return results


def write_outputs(output_dir: Path, payload: dict) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "npu_results.json").write_text(json.dumps(payload, indent=2, sort_keys=True))
    lines = ["# NPU FlexAttention CATLASS MVP Test Results", ""]
    lines.append("## Correctness")
    for row in payload["correctness"]:
        lines.append(f"- {row['name']}: {row['status']}, max_abs={row.get('max_abs_diff')}, mean_abs={row.get('mean_abs_diff')}")
        if row.get("message"):
            lines.append(f"  message: {row['message']}")
    lines.append("")
    lines.append("## Performance")
    for row in payload["benchmark"]:
        lines.append(f"- {row['name']}: {row['status']}, median_ms={row.get('median_ms')}, mean_ms={row.get('mean_ms')}, min_ms={row.get('min_ms')}")
        if row.get("message"):
            lines.append(f"  message: {row['message']}")
    (output_dir / "npu_results.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--correctness", action="store_true")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, default=Path("/tmp/flexatten_catlass_results"))
    args = parser.parse_args()

    run_correctness = args.all or args.correctness or not args.benchmark
    run_benchmark = args.all or args.benchmark

    print("torch", torch.__version__)
    print("torch_npu", torch_npu.__file__)
    print("device_count", torch.npu.device_count())

    payload = {
        "env": {
            "torch": torch.__version__,
            "torch_npu": torch_npu.__file__,
            "device_count": torch.npu.device_count(),
            "catlass_dir": os.environ.get("TORCHINDUCTOR_NPU_CATLASS_DIR"),
        },
        "correctness": [],
        "benchmark": [],
    }
    if run_correctness:
        payload["correctness"] = [asdict(row) for row in correctness_cases()]
    if run_benchmark:
        payload["benchmark"] = [asdict(row) for row in benchmark_cases(args.warmup, args.repeat)]
    write_outputs(args.output_dir, payload)
    print(json.dumps(payload, indent=2, sort_keys=True))

    failures = [row for group in ("correctness", "benchmark") for row in payload[group] if row["status"] == "FAIL"]
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
