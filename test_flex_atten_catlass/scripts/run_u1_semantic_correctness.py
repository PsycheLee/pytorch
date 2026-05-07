"""FAI-U1 semantic usability verifier.

Run inside the flexatten-910b:v1 container. It verifies the semantic envelope
added after U0: no-mask/causal masks and identity/constant score scaling.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

os.environ.setdefault("TORCHINDUCTOR_NPU_CATLASS_DIR", "/home/whzhang/catlass-flexatten")
os.environ.setdefault("TORCHINDUCTOR_NPU_FLEX_ATTENTION_FAI_LOG", "1")

REPO_ROOT = Path(__file__).resolve().parents[2]
STEM = "20260507_fai_u1_semantic"
CACHE_DIR = Path(os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", f"/tmp/{STEM}_cache_{os.getpid()}"))
RESULTS_DIR = REPO_ROOT / "test_flex_atten_catlass" / "results"
ARTIFACT_DIR = REPO_ROOT / "test_flex_atten_catlass" / "artifacts" / f"{STEM}_usability"

import torch
import torch_npu  # noqa: F401
from torch.nn.attention.flex_attention import create_block_mask, flex_attention

BATCH = 1
HEADS = 8
SEQ = 128
HEAD_DIM = 128
DTYPE = torch.float16
DEVICE = "npu"
ATOL = 5e-2
RTOL = 5e-2


@dataclass
class CaseSpec:
    name: str
    mask_kind: str
    score_kind: str
    score_multiplier: float
    mask_type: int


@dataclass
class CaseResult:
    name: str
    status: str
    backend_requested: str
    mask_kind: str
    score_kind: str
    expected_mask_type: int | None = None
    expected_score_scale_multiplier: float | None = None
    backend_selected: str | None = None
    max_abs_diff: float | None = None
    mean_abs_diff: float | None = None
    matching_wrapper_paths: list[str] | None = None
    generated_wrapper_count: int | None = None
    message: str = ""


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


def causal_mask(b, h, q_idx, kv_idx):
    return q_idx >= kv_idx


def diagonal_mask(b, h, q_idx, kv_idx):
    return q_idx == kv_idx


def score_half(score, b, h, q_idx, kv_idx):
    return score * 0.5


def score_add_one(score, b, h, q_idx, kv_idx):
    return score + 1.0


def make_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return tuple(
        torch.randn(BATCH, HEADS, SEQ, HEAD_DIM, device=DEVICE, dtype=DTYPE)
        for _ in range(3)
    )  # type: ignore[return-value]


def make_causal_block_mask():
    return create_block_mask(causal_mask, BATCH, HEADS, SEQ, SEQ, device=DEVICE)


def make_diagonal_block_mask():
    return create_block_mask(diagonal_mask, BATCH, HEADS, SEQ, SEQ, device=DEVICE)


def reference_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, *, causal: bool, score_multiplier: float) -> torch.Tensor:
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * (1.0 / math.sqrt(HEAD_DIM))
    scores = scores * score_multiplier
    if causal:
        keep = torch.ones(SEQ, SEQ, device=DEVICE, dtype=torch.bool).tril()
        scores = scores.masked_fill(~keep, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return torch.matmul(probs, v.float()).to(DTYPE)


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


def copy_artifacts() -> list[str]:
    generated_dir = ARTIFACT_DIR / "generated_catlass"
    generated_dir.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    for wrapper in find_generated_wrappers(CACHE_DIR):
        target = generated_dir / wrapper.name
        shutil.copy2(wrapper, target)
        copied.append(str(target.relative_to(REPO_ROOT)))
    write_manifest(copied)
    return copied


def wrapper_matches(path: Path, mask_type: int, score_multiplier: float) -> bool:
    try:
        text = path.read_text(errors="ignore")
    except OSError:
        return False
    mask_ok = re.search(rf"constexpr\s+int32_t\s+maskType\s*=\s*{mask_type}\s*;", text) is not None
    scale_match = re.search(r"constexpr\s+float\s+scoreScaleMultiplier\s*=\s*([0-9.eE+-]+)f\s*;", text)
    if not scale_match:
        return False
    try:
        scale_ok = math.isclose(float(scale_match.group(1)), score_multiplier, rel_tol=1e-7, abs_tol=1e-7)
    except ValueError:
        scale_ok = False
    return mask_ok and scale_ok


def matching_wrappers(mask_type: int, score_multiplier: float) -> list[str]:
    copy_artifacts()
    matches = [
        path for path in (ARTIFACT_DIR / "generated_catlass").glob("*.cpp")
        if wrapper_matches(path, mask_type, score_multiplier)
    ]
    return [str(path.relative_to(REPO_ROOT)) for path in sorted(matches)]


def write_manifest(copied: list[str]) -> None:
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    lines = ["# FAI-U1 Semantic Usability Artifacts", "", f"Inductor cache: `{CACHE_DIR}`", ""]
    lines.append("## Generated CATLASS Wrappers")
    if copied:
        lines.extend(f"- `{path}`" for path in copied)
    else:
        lines.append("- No generated CATLASS wrapper found.")
    (ARTIFACT_DIR / "MANIFEST.md").write_text("\n".join(lines) + "\n")


def run_positive_case(spec: CaseSpec) -> CaseResult:
    q, k, v = make_inputs()
    ref = reference_attention(q, k, v, causal=spec.mask_kind == "causal", score_multiplier=spec.score_multiplier)
    kwargs = {"kernel_options": {"BACKEND": "CATLASS"}}
    if spec.mask_kind == "causal":
        kwargs["block_mask"] = make_causal_block_mask()
    if spec.score_kind == "constant_scale":
        kwargs["score_mod"] = score_half
    try:
        compiled = torch.compile(flex_attention, fullgraph=True, dynamic=False)
        out = compiled(q, k, v, **kwargs)
        synchronize()
    except Exception as exc:
        return CaseResult(spec.name, "FAIL", "CATLASS", spec.mask_kind, spec.score_kind, spec.mask_type, spec.score_multiplier, message=summarize_exception(exc))

    diff = (out - ref).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    try:
        torch.testing.assert_close(out, ref, atol=ATOL, rtol=RTOL)
    except Exception as exc:
        return CaseResult(spec.name, "FAIL", "CATLASS", spec.mask_kind, spec.score_kind, spec.mask_type, spec.score_multiplier, max_abs_diff=max_abs, mean_abs_diff=mean_abs, message=summarize_exception(exc))

    matches = matching_wrappers(spec.mask_type, spec.score_multiplier)
    status = "PASS" if matches else "FAIL"
    message = "" if matches else "no generated CATLASS wrapper matched expected maskType/scoreScaleMultiplier"
    return CaseResult(
        spec.name,
        status,
        "CATLASS",
        spec.mask_kind,
        spec.score_kind,
        spec.mask_type,
        spec.score_multiplier,
        backend_selected="CATLASS_FAI" if matches else "UNKNOWN",
        max_abs_diff=max_abs,
        mean_abs_diff=mean_abs,
        matching_wrapper_paths=matches,
        generated_wrapper_count=len(find_generated_wrappers(CACHE_DIR)),
        message=message,
    )


def run_negative_score_case() -> CaseResult:
    q, k, v = make_inputs()
    try:
        compiled = torch.compile(flex_attention, fullgraph=True, dynamic=False)
        compiled(q, k, v, score_mod=score_add_one, kernel_options={"BACKEND": "CATLASS"})
        synchronize()
    except Exception as exc:
        message = summarize_exception(exc)
        ok = "score_mod" in message and "CATLASS FAI cannot be used" in message
        return CaseResult("reject_custom_score_add_one", "PASS" if ok else "FAIL", "CATLASS", "no_mask", "unsupported", message=message)
    return CaseResult("reject_custom_score_add_one", "FAIL", "CATLASS", "no_mask", "unsupported", message="expected explicit CATLASS rejection")


def run_negative_mask_case() -> CaseResult:
    q, k, v = make_inputs()
    try:
        compiled = torch.compile(flex_attention, fullgraph=True, dynamic=False)
        compiled(q, k, v, block_mask=make_diagonal_block_mask(), kernel_options={"BACKEND": "CATLASS"})
        synchronize()
    except Exception as exc:
        message = summarize_exception(exc)
        ok = "mask_mod" in message and "CATLASS FAI cannot be used" in message
        return CaseResult("reject_custom_diagonal_mask", "PASS" if ok else "FAIL", "CATLASS", "unsupported", "identity", message=message)
    return CaseResult("reject_custom_diagonal_mask", "FAIL", "CATLASS", "unsupported", "identity", message="expected explicit CATLASS rejection")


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
    q, k, v = make_inputs()
    compiled = torch.compile(flex_attention, fullgraph=True, dynamic=False)
    causal = make_causal_block_mask()
    specs: list[tuple[str, Callable[[], torch.Tensor]]] = [
        ("eager_sdpa_no_mask", lambda: torch.nn.functional.scaled_dot_product_attention(q, k, v)),
        ("catlass_no_mask_identity", lambda: compiled(q, k, v, kernel_options={"BACKEND": "CATLASS"})),
        ("catlass_causal_identity", lambda: compiled(q, k, v, block_mask=causal, kernel_options={"BACKEND": "CATLASS"})),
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
    lines = ["# FAI-U1 Semantic Usability Results", "", "## Correctness / Guards"]
    for row in payload["correctness"]:
        lines.append(
            f"- {row['name']}: {row['status']}, backend={row.get('backend_selected')}, "
            f"maskType={row.get('expected_mask_type')}, scoreScale={row.get('expected_score_scale_multiplier')}, "
            f"max_abs={row.get('max_abs_diff')}"
        )
        if row.get("matching_wrapper_paths"):
            lines.append(f"  wrappers: {', '.join(row['matching_wrapper_paths'])}")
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
    torch.manual_seed(1)
    print("torch", torch.__version__)
    print("torch_npu", torch_npu.__file__)
    print("cache_dir", CACHE_DIR)
    specs = [
        CaseSpec("no_mask_identity", "no_mask", "identity", 1.0, 0),
        CaseSpec("causal_identity", "causal", "identity", 1.0, 2),
        CaseSpec("no_mask_score_half", "no_mask", "constant_scale", 0.5, 0),
        CaseSpec("causal_score_half", "causal", "constant_scale", 0.5, 2),
    ]
    correctness = [asdict(run_positive_case(spec)) for spec in specs]
    correctness.append(asdict(run_negative_score_case()))
    correctness.append(asdict(run_negative_mask_case()))
    payload = {
        "stage": "FAI-U1",
        "env": {
            "torch": torch.__version__,
            "torch_npu": torch_npu.__file__,
            "catlass_dir": os.environ.get("TORCHINDUCTOR_NPU_CATLASS_DIR"),
            "cache_dir": str(CACHE_DIR),
        },
        "correctness": correctness,
        "benchmark": [asdict(row) for row in benchmark_cases()],
    }
    copy_artifacts()
    write_outputs(payload)
    print(json.dumps(payload, indent=2, sort_keys=True))
    failures = [row for group in ("correctness", "benchmark") for row in payload[group] if row["status"] == "FAIL"]
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
