"""CPU-offload precision validation test suite.

Tests that the cpu_offload=True option correctly moves captured tensors
and saved graph inputs to CPU during execution, and that validation
produces correct results after migrating data back to GPU.

Covers static, dynamic, and multi-shape scenarios for both training
and inference.

Usage:
    python test_cpu_offload.py              # run all tests
    python test_cpu_offload.py --verbose    # show full reports
    python test_cpu_offload.py --select 3   # run only test #3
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


class ResidualBlock(nn.Module):
    def __init__(self, d=128, bottleneck=64):
        super().__init__()
        self.down = nn.Linear(d, bottleneck)
        self.up = nn.Linear(bottleneck, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        h = F.gelu(self.down(self.norm(x)))
        return x + self.up(h)


class BranchAndMerge(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.shared = nn.Linear(d, d)
        self.branch_a = nn.Sequential(nn.Linear(d, d), nn.ReLU())
        self.branch_b = nn.Sequential(nn.Linear(d, d), nn.Sigmoid())
        self.merge = nn.Linear(d, d)

    def forward(self, x):
        h = self.shared(x)
        a = self.branch_a(h)
        b = self.branch_b(h)
        return self.merge(a * b + h)


# ============================================================
# Helpers
# ============================================================


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _scalar_loss(out):
    if isinstance(out, (tuple, list)):
        return sum(o.sum() for o in out)
    return out.sum()


# ============================================================
# Test framework
# ============================================================


@dataclass
class OffloadTestCase:
    name: str
    build_model: Callable
    build_inputs: Callable
    mode: str  # "train" or "inference"
    dynamic: bool
    atol: float = 1e-3
    rtol: float = 1e-3


def run_offload_test(tc: OffloadTestCase, verbose: bool = False) -> tuple[bool, str]:
    model = tc.build_model()
    if tc.mode == "train":
        model.train()
    else:
        model.eval()

    inputs_list = tc.build_inputs()
    reporters = [] if not verbose else None

    try:
        import validator
        validator.enable(
            accelerator="gpu_triton",
            atol=tc.atol, rtol=tc.rtol,
            reporters=reporters,
            cpu_offload=True,
        )

        compiled = torch.compile(model, backend="inductor", dynamic=tc.dynamic)

        all_reports = []
        for i, x in enumerate(inputs_list):
            with validator.capture():
                if tc.mode == "train":
                    model.zero_grad()
                    output = compiled(x)
                    loss = _scalar_loss(output)
                    loss.backward()
                else:
                    with torch.no_grad():
                        output = compiled(x)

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

    mode_tag = f"{'dynamic' if tc.dynamic else 'static'}-{tc.mode}"
    parts = [f"kernel {total_pass}/{total_kernels} pass"]
    if total_fail:
        parts.append(f"{total_fail} FAIL")
    if total_err:
        parts.append(f"{total_err} ERROR")
    if total_skip:
        parts.append(f"{total_skip} skip")
    parts.append(f"mode={mode_tag}+offload")
    parts.append(f"shapes={','.join(shapes_tested)}")

    return ok, ", ".join(parts)


# ============================================================
# Test cases
# ============================================================

TESTS: list[OffloadTestCase] = [
    # --- Static train + offload ---
    OffloadTestCase(
        name="1. Pointwise static train + offload",
        build_model=lambda: PointwiseFusion(d=128).to(_device()),
        build_inputs=lambda: [torch.randn(32, 64, device=_device())],
        mode="train",
        dynamic=False,
    ),
    OffloadTestCase(
        name="2. LayerNorm+MLP static train + offload",
        build_model=lambda: LayerNormMLP(d=256, d_ff=512).to(_device()),
        build_inputs=lambda: [torch.randn(4, 32, 256, device=_device())],
        mode="train",
        dynamic=False,
    ),

    # --- Dynamic train + offload (single shape) ---
    OffloadTestCase(
        name="3. Pointwise dynamic train + offload (single)",
        build_model=lambda: PointwiseFusion(d=128).to(_device()),
        build_inputs=lambda: [torch.randn(32, 64, device=_device())],
        mode="train",
        dynamic=True,
    ),

    # --- Dynamic train + offload (multi-shape) ---
    OffloadTestCase(
        name="4. Pointwise dynamic train + offload (multi-shape)",
        build_model=lambda: PointwiseFusion(d=128).to(_device()),
        build_inputs=lambda: [
            torch.randn(16, 64, device=_device()),
            torch.randn(64, 64, device=_device()),
        ],
        mode="train",
        dynamic=True,
    ),
    OffloadTestCase(
        name="5. LayerNorm+MLP dynamic train + offload (multi-shape)",
        build_model=lambda: LayerNormMLP(d=256, d_ff=512).to(_device()),
        build_inputs=lambda: [
            torch.randn(2, 16, 256, device=_device()),
            torch.randn(8, 64, 256, device=_device()),
        ],
        mode="train",
        dynamic=True,
    ),
    OffloadTestCase(
        name="6. ResidualBlock dynamic train + offload (multi-shape)",
        build_model=lambda: ResidualBlock(d=128, bottleneck=64).to(_device()),
        build_inputs=lambda: [
            torch.randn(4, 128, device=_device()),
            torch.randn(16, 128, device=_device()),
        ],
        mode="train",
        dynamic=True,
    ),
    OffloadTestCase(
        name="7. BranchAndMerge dynamic train + offload (multi-shape)",
        build_model=lambda: BranchAndMerge(d=128).to(_device()),
        build_inputs=lambda: [
            torch.randn(4, 128, device=_device()),
            torch.randn(32, 128, device=_device()),
        ],
        mode="train",
        dynamic=True,
    ),

    # --- Dynamic inference + offload ---
    OffloadTestCase(
        name="8. Pointwise dynamic inference + offload (multi-shape)",
        build_model=lambda: PointwiseFusion(d=128).to(_device()),
        build_inputs=lambda: [
            torch.randn(16, 64, device=_device()),
            torch.randn(64, 64, device=_device()),
        ],
        mode="inference",
        dynamic=True,
    ),

    # --- 3 shapes + offload ---
    OffloadTestCase(
        name="9. Pointwise dynamic train + offload (3 shapes)",
        build_model=lambda: PointwiseFusion(d=128).to(_device()),
        build_inputs=lambda: [
            torch.randn(8, 64, device=_device()),
            torch.randn(32, 64, device=_device()),
            torch.randn(64, 64, device=_device()),
        ],
        mode="train",
        dynamic=True,
    ),
]


# ============================================================
# Main
# ============================================================


def main():
    parser = argparse.ArgumentParser(description="CPU-offload validation test suite")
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
    print("  CPU-Offload Validation Test Suite")
    print("=" * 72)

    results: list[tuple[str, bool, str, float]] = []

    for tc in tests:
        print(f"\n{'─' * 72}")
        print(f"  {tc.name}")
        print(f"{'─' * 72}")

        torch._dynamo.reset()

        t0 = time.time()
        ok, summary = run_offload_test(tc, verbose=args.verbose)
        elapsed = time.time() - t0

        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {summary}  ({elapsed:.1f}s)")
        results.append((tc.name, ok, summary, elapsed))

    # Final summary
    print(f"\n{'=' * 72}")
    print("  Summary (CPU-Offload Validation)")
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
