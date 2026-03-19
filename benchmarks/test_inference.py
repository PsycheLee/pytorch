"""Inference-mode precision validation test suite.

Validates that forward-only compiled kernels produce results matching
eager references.  Covers static shapes, dynamic shapes, and the
cpu_offload option.

Usage:
    python test_inference.py              # run all tests
    python test_inference.py --verbose    # show full reports
    python test_inference.py --select 3   # run only test #3
"""

import argparse
import sys
import time
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# Models
# ============================================================


class PointwiseFusion(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.fc1 = nn.Linear(64, d)
        self.fc2 = nn.Linear(d, d)

    def forward(self, x):
        x = self.fc1(x)
        x = torch.relu(x) + 0.1
        x = torch.tanh(x) * 1.5
        x = torch.relu(x) + 0.05
        x = torch.sigmoid(x)
        x = self.fc2(x)
        x = torch.sigmoid(x) - 0.2
        x = torch.relu(x) * 0.8
        x = torch.tanh(x) + 0.1
        return torch.relu(x)


class LayerNormMLP(nn.Module):
    def __init__(self, d=256, d_ff=512):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, d_ff)
        self.fc2 = nn.Linear(d_ff, d)

    def forward(self, x):
        h = self.norm(x)
        h = F.gelu(self.fc1(h))
        return x + self.fc2(h)


class TransformerBlock(nn.Module):
    def __init__(self, d=256, n_heads=4, d_ff=512):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.out_proj = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, d_ff), nn.GELU(), nn.Linear(d_ff, d),
        )
        self.n_heads = n_heads
        self.d_head = d // n_heads

    def forward(self, x):
        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        B, T, _ = q.shape
        reshape = lambda t: t.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        q, k, v = reshape(q), reshape(k), reshape(v)
        attn = (q @ k.transpose(-2, -1)) / (self.d_head ** 0.5)
        out = (attn.softmax(dim=-1) @ v).transpose(1, 2).contiguous().view(B, T, -1)
        x = x + self.out_proj(out)
        return x + self.ffn(self.norm2(x))


class ResidualBlock(nn.Module):
    def __init__(self, d=128, bottleneck=64):
        super().__init__()
        self.down = nn.Linear(d, bottleneck)
        self.up = nn.Linear(bottleneck, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        h = F.gelu(self.down(self.norm(x)))
        return x + self.up(h)


class DeepChain(nn.Module):
    def __init__(self, d=128, depth=4):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(d, d) for _ in range(depth)])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(depth)])

    def forward(self, x):
        for fc, norm in zip(self.layers, self.norms):
            x = x + F.gelu(norm(fc(x)))
        return x


# ============================================================
# Helpers
# ============================================================


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ============================================================
# Test framework
# ============================================================


@dataclass
class InferTestCase:
    name: str
    build_model: Callable
    build_inputs: Callable  # returns list[Tensor]; multiple = multi-shape
    dynamic: bool
    cpu_offload: bool = False
    atol: float = 1e-3
    rtol: float = 1e-3


def run_infer_test(tc: InferTestCase, verbose: bool = False) -> tuple[bool, str]:
    model = tc.build_model()
    model.eval()

    inputs_list = tc.build_inputs()
    reporters = [] if not verbose else None

    try:
        import validator
        validator.enable(
            accelerator="gpu_triton",
            atol=tc.atol, rtol=tc.rtol,
            reporters=reporters,
            cpu_offload=tc.cpu_offload,
        )

        compiled = torch.compile(model, backend="inductor", dynamic=tc.dynamic)

        all_reports = []
        for i, x in enumerate(inputs_list):
            with validator.capture():
                with torch.no_grad():
                    compiled(x)

            report = validator.report()
            all_reports.append((i, x.shape, report))

        validator.disable()

    except Exception as e:
        try:
            validator.disable()
        except Exception:
            pass
        import traceback
        traceback.print_exc()
        return False, f"EXCEPTION: {e}"

    total_kernels = 0
    total_pass = 0
    total_fail = 0
    total_err = 0
    total_skip = 0
    shapes_tested = []

    for _, shape, report in all_reports:
        shapes_tested.append(str(list(shape)))
        for r in report.kernel_results:
            total_kernels += 1
            if r.status == "PASS":
                total_pass += 1
            elif r.status == "FAIL":
                total_fail += 1
            elif r.status == "ERROR":
                total_err += 1
            elif r.status == "SKIP":
                total_skip += 1

    ok = total_fail == 0 and total_err == 0

    parts = [f"kernel {total_pass}/{total_kernels} pass"]
    if total_fail:
        parts.append(f"{total_fail} FAIL")
    if total_err:
        parts.append(f"{total_err} ERROR")
    if total_skip:
        parts.append(f"{total_skip} skip")
    mode_tag = "dynamic" if tc.dynamic else "static"
    if tc.cpu_offload:
        mode_tag += "+offload"
    parts.append(f"mode={mode_tag}")
    parts.append(f"shapes={','.join(shapes_tested)}")

    return ok, ", ".join(parts)


# ============================================================
# Test cases
# ============================================================

TESTS: list[InferTestCase] = [
    # --- Static inference ---
    InferTestCase(
        name="1. Pointwise static inference",
        build_model=lambda: PointwiseFusion(d=128).to(_device()),
        build_inputs=lambda: [torch.randn(32, 64, device=_device())],
        dynamic=False,
    ),
    InferTestCase(
        name="2. LayerNorm+MLP static inference",
        build_model=lambda: LayerNormMLP(d=256, d_ff=512).to(_device()),
        build_inputs=lambda: [torch.randn(4, 32, 256, device=_device())],
        dynamic=False,
    ),
    InferTestCase(
        name="3. TransformerBlock static inference",
        build_model=lambda: TransformerBlock(d=256, n_heads=4, d_ff=512).to(_device()),
        build_inputs=lambda: [torch.randn(2, 32, 256, device=_device())],
        dynamic=False,
    ),

    # --- Dynamic inference, single shape ---
    InferTestCase(
        name="4. Pointwise dynamic inference (single shape)",
        build_model=lambda: PointwiseFusion(d=128).to(_device()),
        build_inputs=lambda: [torch.randn(32, 64, device=_device())],
        dynamic=True,
    ),

    # --- Dynamic inference, multiple shapes ---
    InferTestCase(
        name="5. Pointwise dynamic inference (multi-shape)",
        build_model=lambda: PointwiseFusion(d=128).to(_device()),
        build_inputs=lambda: [
            torch.randn(8, 64, device=_device()),
            torch.randn(48, 64, device=_device()),
        ],
        dynamic=True,
    ),
    InferTestCase(
        name="6. LayerNorm+MLP dynamic inference (multi-shape)",
        build_model=lambda: LayerNormMLP(d=256, d_ff=512).to(_device()),
        build_inputs=lambda: [
            torch.randn(1, 8, 256, device=_device()),
            torch.randn(4, 32, 256, device=_device()),
        ],
        dynamic=True,
    ),
    InferTestCase(
        name="7. ResidualBlock dynamic inference (multi-shape)",
        build_model=lambda: ResidualBlock(d=128, bottleneck=64).to(_device()),
        build_inputs=lambda: [
            torch.randn(4, 128, device=_device()),
            torch.randn(32, 128, device=_device()),
        ],
        dynamic=True,
    ),
    InferTestCase(
        name="8. DeepChain dynamic inference (multi-shape)",
        build_model=lambda: DeepChain(d=128, depth=4).to(_device()),
        build_inputs=lambda: [
            torch.randn(2, 8, 128, device=_device()),
            torch.randn(4, 16, 128, device=_device()),
        ],
        dynamic=True,
        # NOTE: This test has known pre-existing failures in buffer mapping
        # for fused add+gelu+layer_norm inference kernels (also fails with
        # static shapes). Not related to dynamic shape support.
    ),

    # --- CPU offload + dynamic inference ---
    InferTestCase(
        name="9. Pointwise dynamic + cpu_offload inference",
        build_model=lambda: PointwiseFusion(d=128).to(_device()),
        build_inputs=lambda: [
            torch.randn(16, 64, device=_device()),
            torch.randn(64, 64, device=_device()),
        ],
        dynamic=True,
        cpu_offload=True,
    ),
    InferTestCase(
        name="10. LayerNorm+MLP dynamic + cpu_offload inference",
        build_model=lambda: LayerNormMLP(d=256, d_ff=512).to(_device()),
        build_inputs=lambda: [
            torch.randn(2, 16, 256, device=_device()),
            torch.randn(8, 64, 256, device=_device()),
        ],
        dynamic=True,
        cpu_offload=True,
    ),
]


# ============================================================
# Main
# ============================================================


def main():
    parser = argparse.ArgumentParser(description="Inference validation test suite")
    parser.add_argument("--verbose", action="store_true", help="Show full reports")
    parser.add_argument("--select", type=int, default=None, help="Run only test #N")
    args = parser.parse_args()

    tests = TESTS
    if args.select is not None:
        tests = [t for t in TESTS if t.name.startswith(f"{args.select}.")]
        if not tests:
            print(f"No test #{args.select} found.")
            sys.exit(1)

    print("=" * 72)
    print("  Inference Validation Test Suite")
    print("=" * 72)

    results: list[tuple[str, bool, str, float]] = []

    for tc in tests:
        print(f"\n{'─' * 72}")
        print(f"  {tc.name}")
        print(f"{'─' * 72}")

        torch._dynamo.reset()

        t0 = time.time()
        ok, summary = run_infer_test(tc, verbose=args.verbose)
        elapsed = time.time() - t0

        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {summary}  ({elapsed:.1f}s)")
        results.append((tc.name, ok, summary, elapsed))

    # Final summary
    print(f"\n{'=' * 72}")
    print("  Summary (Inference Validation)")
    print(f"{'=' * 72}")
    all_pass = True
    for name, ok, summary, elapsed in results:
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {name}")
        print(f"         {summary}  ({elapsed:.1f}s)")
        if not ok:
            all_pass = False

    total = len(results)
    passed = sum(1 for _, ok, _, _ in results if ok)
    print(f"\n  {passed}/{total} tests passed.")
    print(f"{'=' * 72}")

    sys.exit(0 if all_pass else 1)


if __name__ == "__main__":
    main()
