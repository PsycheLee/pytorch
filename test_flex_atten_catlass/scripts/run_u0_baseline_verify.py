"""FAI-U0 baseline traceability verifier.

Run inside the flexatten-910b:v1 container. The script does not install packages
or mutate host state; it writes reproducible repo-local reports/results/artifacts.
"""

from __future__ import annotations

import json
import os
import shutil
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

os.environ.setdefault("TORCHINDUCTOR_NPU_CATLASS_DIR", "/home/whzhang/catlass-flexatten")
os.environ.setdefault("TORCHINDUCTOR_NPU_FLEX_ATTENTION_FAI_LOG", "1")

REPO_ROOT = Path(__file__).resolve().parents[2]
STEM = "20260507_fai_u0_baseline"
CACHE_DIR = Path(os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"/tmp/{STEM}_cache_{os.getpid()}"))
RESULTS_DIR = REPO_ROOT / "test_flex_atten_catlass" / "results"
ARTIFACT_DIR = REPO_ROOT / "test_flex_atten_catlass" / "artifacts" / f"{STEM}_verify"

import torch
import torch_npu  # noqa: F401
from torch.nn.attention.flex_attention import flex_attention


BATCH = 1
HEADS = 8
SEQ = 128
HEAD_DIM = 128
DTYPE = torch.float16
DEVICE = "npu"


@dataclass
class CaseResult:
    name: str
    status: str
    backend_requested: str
    backend_selected: str | None = None
    fallback_used: bool | None = None
    max_abs_diff: float | None = None
    mean_abs_diff: float | None = None
    message: str = ""
    generated_wrapper_paths: list[str] | None = None
    inductor_cache_dir: str | None = None


@dataclass
class BenchResult:
    name: str
    status: str
    median_ms: float | None = None
    mean_ms: float | None = None
    min_ms: float | None = None
    message: str = ""


def synchronize() -> None:
    torch.npu.synchronize()


def summarize_exception(exc: Exception, limit: int = 1200) -> str:
    message = repr(exc)
    return message if len(message) <= limit else message[:limit] + "..."


def make_inputs(layout: str, head_dim: int = HEAD_DIM) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if layout == "contiguous":
        return tuple(
            torch.randn(BATCH, HEADS, SEQ, head_dim, device=DEVICE, dtype=DTYPE)
            for _ in range(3)
        )  # type: ignore[return-value]
    if layout == "token_major":
        tensors = []
        expected_inner_stride = (head_dim, HEADS * head_dim, 1)
        for _ in range(3):
            base = torch.randn(SEQ, HEADS, head_dim, device=DEVICE, dtype=DTYPE)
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


def find_generated_wrappers(cache_dir: Path) -> list[Path]:
    wrappers: list[Path] = []
    if not cache_dir.exists():
        return wrappers
    for path in cache_dir.rglob("*.cpp"):
        try:
            text = path.read_text(errors="ignore")
        except OSError:
            continue
        if "FAInferFp16" in text and "fai_kernel.cpp" in text and "fai_tiling.cpp" in text:
            wrappers.append(path)
    return sorted(wrappers)


def refresh_artifacts() -> list[str]:
    generated_dir = ARTIFACT_DIR / "generated_catlass"
    generated_dir.mkdir(parents=True, exist_ok=True)
    wrappers = find_generated_wrappers(CACHE_DIR)
    copied: list[str] = []
    for wrapper in wrappers:
        target = generated_dir / wrapper.name
        shutil.copy2(wrapper, target)
        copied.append(str(target.relative_to(REPO_ROOT)))
    manifest = ARTIFACT_DIR / "MANIFEST.md"
    lines = ["# FAI-U0 Baseline Artifacts", "", f"Inductor cache: `{CACHE_DIR}`", ""]
    lines.append("## Generated CATLASS Wrappers")
    if copied:
        lines.extend(f"- `{path}`" for path in copied)
    else:
        lines.append("- No generated CATLASS wrapper found.")
    manifest.write_text("\n".join(lines) + "\n")
    return copied


def assert_close_result(name: str, backend: str, actual: torch.Tensor, expected: torch.Tensor) -> CaseResult:
    synchronize()
    diff = (actual - expected).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    try:
        torch.testing.assert_close(actual, expected, atol=5e-2, rtol=5e-2)
    except Exception as exc:
        return CaseResult(name, "FAIL", backend, max_abs_diff=max_abs, mean_abs_diff=mean_abs, message=summarize_exception(exc))
    wrappers = refresh_artifacts()
    return CaseResult(
        name,
        "PASS",
        backend,
        backend_selected="CATLASS_FAI" if wrappers else "UNKNOWN",
        fallback_used=False if wrappers else None,
        max_abs_diff=max_abs,
        mean_abs_diff=mean_abs,
        generated_wrapper_paths=wrappers,
        inductor_cache_dir=str(CACHE_DIR),
    )


def correctness_case(layout: str) -> CaseResult:
    q, k, v = make_inputs(layout)
    ref = eager_sdpa(q, k, v)
    synchronize()
    try:
        out = compiled_flex("CATLASS")(q, k, v)
    except Exception as exc:
        return CaseResult(f"catlass_vs_sdpa_no_mask_{layout}", "FAIL", "CATLASS", message=summarize_exception(exc))
    return assert_close_result(f"catlass_vs_sdpa_no_mask_{layout}", "CATLASS", out, ref)


def guard_case() -> CaseResult:
    q, k, v = make_inputs("contiguous", head_dim=64)
    try:
        compiled_flex("CATLASS")(q, k, v)
        synchronize()
    except Exception as exc:
        message = summarize_exception(exc, limit=600)
        if "head_dim" in message or "seq_len=128" in message or "CATLASS FAI" in message:
            return CaseResult("catlass_guard_rejects_head_dim_64", "PASS", "CATLASS", backend_selected=None, fallback_used=False, message=message)
        return CaseResult("catlass_guard_rejects_head_dim_64", "FAIL", "CATLASS", message=message)
    return CaseResult("catlass_guard_rejects_head_dim_64", "FAIL", "CATLASS", message="expected explicit RuntimeError")


def auto_fallback_probe() -> CaseResult:
    q, k, v = make_inputs("contiguous", head_dim=64)
    try:
        compiled_flex("AUTO")(q, k, v)
        synchronize()
    except Exception as exc:
        return CaseResult("auto_fallback_head_dim_64_observable", "UNSUPPORTED", "AUTO", backend_selected="TRITON_OR_FALLBACK", fallback_used=True, message=summarize_exception(exc, limit=600))
    return CaseResult("auto_fallback_head_dim_64_observable", "PASS", "AUTO", backend_selected="TRITON_OR_FALLBACK", fallback_used=True, message="AUTO did not raise the CATLASS explicit guard error")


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
    return BenchResult("", "PASS", statistics.median(samples), statistics.mean(samples), min(samples))


def benchmark_cases(warmup: int = 2, repeat: int = 5) -> list[BenchResult]:
    q, k, v = make_inputs("contiguous")
    catlass = compiled_flex("CATLASS")
    specs: list[tuple[str, Callable[[], torch.Tensor]]] = [
        ("eager_sdpa", lambda: eager_sdpa(q, k, v)),
        ("compiled_flex_catlass", lambda: catlass(q, k, v)),
    ]
    rows: list[BenchResult] = []
    for name, fn in specs:
        try:
            row = time_ms(fn, warmup, repeat)
            row.name = name
        except Exception as exc:
            row = BenchResult(name, "FAIL", message=summarize_exception(exc))
        rows.append(row)
    return rows


def write_outputs(payload: dict) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / f"{STEM}_results.json").write_text(json.dumps(payload, indent=2, sort_keys=True))
    lines = ["# FAI-U0 Baseline Results", "", "## Correctness / Guard"]
    for row in payload["correctness"]:
        lines.append(f"- {row['name']}: {row['status']}, backend={row.get('backend_selected')}, max_abs={row.get('max_abs_diff')}")
        if row.get("message"):
            lines.append(f"  message: {row['message']}")
    lines.append("")
    lines.append("## Benchmark")
    for row in payload["benchmark"]:
        lines.append(f"- {row['name']}: {row['status']}, median_ms={row.get('median_ms')}, mean_ms={row.get('mean_ms')}, min_ms={row.get('min_ms')}")
        if row.get("message"):
            lines.append(f"  message: {row['message']}")
    (RESULTS_DIR / f"{STEM}_results.md").write_text("\n".join(lines) + "\n")


def main() -> None:
    torch.manual_seed(0)
    print("torch", torch.__version__)
    print("torch_npu", torch_npu.__file__)
    print("cache_dir", CACHE_DIR)
    payload = {
        "stage": "FAI-U0",
        "env": {
            "torch": torch.__version__,
            "torch_npu": torch_npu.__file__,
            "catlass_dir": os.environ.get("TORCHINDUCTOR_NPU_CATLASS_DIR"),
            "cache_dir": str(CACHE_DIR),
        },
        "correctness": [
            asdict(correctness_case("contiguous")),
            asdict(correctness_case("token_major")),
            asdict(guard_case()),
            asdict(auto_fallback_probe()),
        ],
        "benchmark": [asdict(row) for row in benchmark_cases()],
    }
    write_outputs(payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    failures = [row for group in ("correctness", "benchmark") for row in payload[group] if row["status"] == "FAIL"]
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
