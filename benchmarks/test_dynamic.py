"""Dynamic-shape precision validation test suite.

Tests that the deferred-eager architecture correctly handles
torch.compile(dynamic=True):

1. Single invocation with dynamic=True  (basic correctness)
2. Multiple invocations with DIFFERENT shapes  (KernelInfo reuse + eager re-computation)
3. Inference mode with dynamic=True

Usage:
    python test_dynamic.py              # run all tests
    python test_dynamic.py --verbose    # show full reports
    python test_dynamic.py --select 3   # run only test #3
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
# Model Definitions (subset, covering key patterns)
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


class DeepChain(nn.Module):
    def __init__(self, d=128, depth=4):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(d, d) for _ in range(depth)])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(depth)])

    def forward(self, x):
        for fc, norm in zip(self.layers, self.norms):
            x = x + F.gelu(norm(fc(x)))
        return x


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
class DynamicTestCase:
    name: str
    build_model: Callable
    build_inputs: Callable  # returns a list of input tensors (one per invocation)
    mode: str  # "train" or "inference"
    atol: float = 1e-3
    rtol: float = 1e-3


def run_dynamic_test(tc: DynamicTestCase, verbose: bool = False) -> tuple[bool, str]:
    """Run a dynamic-shape validation test.

    Compilation and validation happen within a single enable/disable cycle.
    The FIRST call to compiled() triggers compilation (hooks fire), and
    subsequent calls with different shapes reuse the compiled code.
    Each invocation is captured and validated independently.
    """
    model = tc.build_model()
    if tc.mode == "train":
        model.train()
    else:
        model.eval()

    inputs_list = tc.build_inputs()
    reporters = [] if not verbose else None

    try:
        import validator
        validator.enable(accelerator="gpu_triton", atol=tc.atol, rtol=tc.rtol, reporters=reporters)

        compiled = torch.compile(model, backend="inductor", dynamic=True)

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

    # Aggregate results
    total_kernels = 0
    total_pass = 0
    total_fail = 0
    total_err = 0
    total_skip = 0
    shapes_tested = []

    for i, shape, report in all_reports:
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
    parts.append(f"shapes={','.join(shapes_tested)}")

    return ok, ", ".join(parts)


# ============================================================
# Test cases
# ============================================================

TESTS: list[DynamicTestCase] = [
    # --- Single invocation, dynamic=True, training ---
    DynamicTestCase(
        name="1. Pointwise dynamic single-shape (train)",
        build_model=lambda: PointwiseFusion(d=128).to(_device()),
        build_inputs=lambda: [torch.randn(32, 64, device=_device())],
        mode="train",
    ),
    DynamicTestCase(
        name="2. LayerNorm+MLP dynamic single-shape (train)",
        build_model=lambda: LayerNormMLP(d=256, d_ff=512).to(_device()),
        build_inputs=lambda: [torch.randn(4, 32, 256, device=_device())],
        mode="train",
    ),

    # --- Multiple shapes, dynamic=True, training ---
    DynamicTestCase(
        name="3. Pointwise dynamic multi-shape (train)",
        build_model=lambda: PointwiseFusion(d=128).to(_device()),
        build_inputs=lambda: [
            torch.randn(16, 64, device=_device()),
            torch.randn(64, 64, device=_device()),
        ],
        mode="train",
    ),
    DynamicTestCase(
        name="4. LayerNorm+MLP dynamic multi-shape (train)",
        build_model=lambda: LayerNormMLP(d=256, d_ff=512).to(_device()),
        build_inputs=lambda: [
            torch.randn(2, 16, 256, device=_device()),
            torch.randn(8, 64, 256, device=_device()),
        ],
        mode="train",
    ),
    DynamicTestCase(
        name="5. ResidualBlock dynamic multi-shape (train)",
        build_model=lambda: ResidualBlock(d=128, bottleneck=64).to(_device()),
        build_inputs=lambda: [
            torch.randn(4, 128, device=_device()),
            torch.randn(16, 128, device=_device()),
        ],
        mode="train",
    ),
    DynamicTestCase(
        name="6. DeepChain dynamic multi-shape (train)",
        build_model=lambda: DeepChain(d=128, depth=4).to(_device()),
        build_inputs=lambda: [
            torch.randn(2, 8, 128, device=_device()),
            torch.randn(4, 16, 128, device=_device()),
        ],
        mode="train",
    ),
    DynamicTestCase(
        name="7. BranchAndMerge dynamic multi-shape (train)",
        build_model=lambda: BranchAndMerge(d=128).to(_device()),
        build_inputs=lambda: [
            torch.randn(4, 128, device=_device()),
            torch.randn(32, 128, device=_device()),
        ],
        mode="train",
    ),

    # --- Inference mode, dynamic=True ---
    DynamicTestCase(
        name="8. Pointwise dynamic (inference)",
        build_model=lambda: PointwiseFusion(d=128).to(_device()),
        build_inputs=lambda: [
            torch.randn(8, 64, device=_device()),
            torch.randn(48, 64, device=_device()),
        ],
        mode="inference",
    ),
    DynamicTestCase(
        name="9. LayerNorm+MLP dynamic (inference)",
        build_model=lambda: LayerNormMLP(d=256, d_ff=512).to(_device()),
        build_inputs=lambda: [
            torch.randn(1, 8, 256, device=_device()),
            torch.randn(4, 32, 256, device=_device()),
        ],
        mode="inference",
    ),

    # --- Three different shapes ---
    DynamicTestCase(
        name="10. Pointwise dynamic 3-shapes (train)",
        build_model=lambda: PointwiseFusion(d=128).to(_device()),
        build_inputs=lambda: [
            torch.randn(8, 64, device=_device()),
            torch.randn(32, 64, device=_device()),
            torch.randn(64, 64, device=_device()),
        ],
        mode="train",
    ),
]


# ============================================================
# Main
# ============================================================


def main():
    parser = argparse.ArgumentParser(description="Dynamic-shape validation test suite")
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
    print("  Dynamic Shape Validation Test Suite")
    print("=" * 72)

    results: list[tuple[str, bool, str, float]] = []

    for tc in tests:
        print(f"\n{'─' * 72}")
        print(f"  {tc.name}")
        print(f"{'─' * 72}")

        torch._dynamo.reset()

        t0 = time.time()
        ok, summary = run_dynamic_test(tc, verbose=args.verbose)
        elapsed = time.time() - t0

        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {summary}  ({elapsed:.1f}s)")
        results.append((tc.name, ok, summary, elapsed))

    # Final summary
    print(f"\n{'=' * 72}")
    print("  Summary (Dynamic Shape Validation)")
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
