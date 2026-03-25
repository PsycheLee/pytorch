"""FineCat backward (training) precision validation test suite.

Tests that backward kernels produced by torch.compile / Inductor pass
kernel-level precision validation against eager references.  Models are
taken from test.py; each test runs forward + backward and validates ALL
kernels (both forward and backward graphs).

Usage:
    python test_train.py              # run all tests
    python test_train.py --verbose    # show full reports
    python test_train.py --select 3   # run only test #3
"""

import argparse
import sys
import time
from dataclasses import dataclass
from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

# import finecat


# ============================================================
# Model Definitions (same as test.py)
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


class StackedTransformer(nn.Module):
    def __init__(self, n_layers=2, d=128, n_heads=4, d_ff=256):
        super().__init__()
        self.embed = nn.Linear(64, d)
        self.layers = nn.ModuleList(
            [TransformerBlock(d, n_heads, d_ff) for _ in range(n_layers)]
        )
        self.head = nn.Linear(d, 32)

    def forward(self, x):
        x = self.embed(x)
        for layer in self.layers:
            x = layer(x)
        return self.head(x)


class ConvBNReLU(nn.Module):
    def __init__(self, in_ch=3, mid_ch=32, out_ch=16):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, mid_ch, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(mid_ch)
        self.conv2 = nn.Conv2d(mid_ch, out_ch, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(out_ch)

    def forward(self, x):
        x = F.silu(self.bn1(self.conv1(x)))
        x = F.silu(self.bn2(self.conv2(x)))
        return x.mean(dim=[2, 3])


class ResidualBlock(nn.Module):
    def __init__(self, d=128, bottleneck=64):
        super().__init__()
        self.down = nn.Linear(d, bottleneck)
        self.up = nn.Linear(bottleneck, d)
        self.norm = nn.LayerNorm(d)

    def forward(self, x):
        h = F.gelu(self.down(self.norm(x)))
        return x + self.up(h)


class SoftmaxMixture(nn.Module):
    def __init__(self, n_experts=4, d=128):
        super().__init__()
        self.gate = nn.Linear(d, n_experts)
        self.experts = nn.ModuleList([nn.Linear(d, d) for _ in range(n_experts)])

    def forward(self, x):
        weights = self.gate(x).softmax(dim=-1)
        expert_outs = torch.stack([e(x) for e in self.experts], dim=-1)
        return (expert_outs * weights.unsqueeze(-2)).sum(dim=-1)


class DeepChain(nn.Module):
    def __init__(self, d=128, depth=6):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(d, d) for _ in range(depth)])
        self.norms = nn.ModuleList([nn.LayerNorm(d) for _ in range(depth)])

    def forward(self, x):
        for fc, norm in zip(self.layers, self.norms):
            x = x + F.gelu(norm(fc(x)))
        return x


class GroupNormModel(nn.Module):
    def __init__(self, d=128, groups=4):
        super().__init__()
        self.fc1 = nn.Linear(d, d)
        self.gn = nn.GroupNorm(groups, d)
        self.fc2 = nn.Linear(d, d)

    def forward(self, x):
        return self.fc2(F.silu(self.gn(self.fc1(x))))


class InplaceMutation(nn.Module):
    def __init__(self, d=128):
        super().__init__()
        self.fc1 = nn.Linear(d, d)
        self.fc2 = nn.Linear(d, d)
        self.fc3 = nn.Linear(d, d)

    def forward(self, x):
        a = self.fc1(x)
        b = self.fc2(x)
        c = self.fc3(x)
        return F.relu(a + b) * torch.sigmoid(c)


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


class DoubleLayerNorm(nn.Module):
    def __init__(self, d=256):
        super().__init__()
        self.norm1 = nn.LayerNorm(d)
        self.fc = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)

    def forward(self, x):
        h = self.norm1(x)
        h = F.gelu(self.fc(h))
        return self.norm2(h + x)


class LayerNormSoftmaxChain(nn.Module):
    def __init__(self, d=128, n_classes=32):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fc = nn.Linear(d, n_classes)
        self.value = nn.Linear(d, d)

    def forward(self, x):
        h = self.norm(x)
        weights = self.fc(h).softmax(dim=-1)
        v = self.value(h)
        return (v.unsqueeze(-1) * weights.unsqueeze(-2)).sum(dim=-1)


# ============================================================
# Test Harness
# ============================================================


@dataclass
class TestCase:
    name: str
    build_model: Callable
    build_input: Callable
    loss_fn: Callable
    atol: float = 1e-3
    rtol: float = 1e-3


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _scalar_loss(out):
    """Generic loss function that handles various output shapes."""
    if isinstance(out, (tuple, list)):
        return sum(o.sum() for o in out)
    return out.sum()


TESTS: list[TestCase] = [
    TestCase(
        name="1. Pointwise Fusion (backward)",
        build_model=lambda: PointwiseFusion(d=128).to(_device()),
        build_input=lambda: torch.randn(32, 64, device=_device()),
        loss_fn=_scalar_loss,
    ),
    TestCase(
        name="2. LayerNorm + MLP (backward)",
        build_model=lambda: LayerNormMLP(d=256, d_ff=512).to(_device()),
        build_input=lambda: torch.randn(4, 32, 256, device=_device()),
        loss_fn=_scalar_loss,
    ),
    TestCase(
        name="3. Single Transformer Block (backward)",
        build_model=lambda: TransformerBlock(d=256, n_heads=4, d_ff=512).to(_device()),
        build_input=lambda: torch.randn(2, 32, 256, device=_device()),
        loss_fn=_scalar_loss,
    ),
    TestCase(
        name="4. Stacked Transformer 2L (backward)",
        build_model=lambda: StackedTransformer(n_layers=2, d=128).to(_device()),
        build_input=lambda: torch.randn(2, 16, 64, device=_device()),
        loss_fn=_scalar_loss,
    ),
    TestCase(
        name="5. Conv + BN + SiLU (backward, train mode)",
        build_model=lambda: ConvBNReLU(3, 32, 16).to(_device()),
        build_input=lambda: torch.randn(2, 3, 32, 32, device=_device()),
        loss_fn=_scalar_loss,
    ),
    TestCase(
        name="6. Residual Bottleneck (backward)",
        build_model=lambda: ResidualBlock(d=128, bottleneck=64).to(_device()),
        build_input=lambda: torch.randn(8, 128, device=_device()),
        loss_fn=_scalar_loss,
    ),
    TestCase(
        name="7. Softmax MoE (backward)",
        build_model=lambda: SoftmaxMixture(n_experts=4, d=128).to(_device()),
        build_input=lambda: torch.randn(4, 128, device=_device()),
        loss_fn=_scalar_loss,
    ),
    TestCase(
        name="8. Deep Chain 6L (backward)",
        build_model=lambda: DeepChain(d=128, depth=6).to(_device()),
        build_input=lambda: torch.randn(4, 16, 128, device=_device()),
        loss_fn=_scalar_loss,
    ),
    TestCase(
        name="9. GroupNorm + SiLU (backward)",
        build_model=lambda: GroupNormModel(d=128, groups=4).to(_device()),
        build_input=lambda: torch.randn(8, 128, device=_device()),
        loss_fn=_scalar_loss,
    ),
    TestCase(
        name="10. In-place Mutation (backward)",
        build_model=lambda: InplaceMutation(d=128).to(_device()),
        build_input=lambda: torch.randn(8, 128, device=_device()),
        loss_fn=_scalar_loss,
    ),
    TestCase(
        name="11. Branch and Merge (backward)",
        build_model=lambda: BranchAndMerge(d=128).to(_device()),
        build_input=lambda: torch.randn(8, 128, device=_device()),
        loss_fn=_scalar_loss,
    ),
    TestCase(
        name="12. Double LayerNorm (backward)",
        build_model=lambda: DoubleLayerNorm(d=256).to(_device()),
        build_input=lambda: torch.randn(4, 32, 256, device=_device()),
        loss_fn=_scalar_loss,
    ),
    TestCase(
        name="13. LayerNorm + Softmax Chain (backward)",
        build_model=lambda: LayerNormSoftmaxChain(d=128, n_classes=32).to(_device()),
        build_input=lambda: torch.randn(4, 16, 128, device=_device()),
        loss_fn=_scalar_loss,
    ),
]


def run_test(tc: TestCase, verbose: bool = False) -> tuple[bool, str]:
    """Run a single backward validation test. Returns (passed, summary_line)."""
    model = tc.build_model()
    model.train()
    x = tc.build_input()

    reporters = [] if not verbose else None

    try:
        import validator
        validator.enable(accelerator="gpu_triton", atol=tc.atol, rtol=tc.rtol, reporters=reporters)

        compiled = torch.compile(model, backend="inductor", dynamic=False)

        with validator.capture():
            output = compiled(x)
            loss = tc.loss_fn(output)
            loss.backward()

        report = validator.report()
        validator.disable()
    except Exception as e:
        try:
            validator.disable()
        except Exception:
            pass
        import traceback
        traceback.print_exc()
        return False, f"EXCEPTION: {e}"

    n_kernel = len(report.kernel_results)
    n_pass = sum(1 for r in report.kernel_results if r.status == "PASS")
    n_fail = sum(1 for r in report.kernel_results if r.status == "FAIL")
    n_err = sum(1 for r in report.kernel_results if r.status == "ERROR")
    n_skip = sum(1 for r in report.kernel_results if r.status == "SKIP")

    n_fwd = sum(1 for r in report.kernel_results if r.graph_type == "forward")
    n_bwd = sum(1 for r in report.kernel_results if r.graph_type == "backward")

    ok = n_fail == 0 and n_err == 0

    parts = [f"kernel {n_pass}/{n_kernel} pass"]
    if n_fail:
        parts.append(f"{n_fail} FAIL")
    if n_err:
        parts.append(f"{n_err} ERROR")
    if n_skip:
        parts.append(f"{n_skip} skip")
    parts.append(f"fwd={n_fwd} bwd={n_bwd}")

    return ok, ", ".join(parts)


def main():
    parser = argparse.ArgumentParser(description="FineCat backward validation test suite")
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
    print("  FineCat Backward Validation Test Suite")
    print("=" * 72)

    results: list[tuple[str, bool, str, float]] = []

    for tc in tests:
        print(f"\n{'─' * 72}")
        print(f"  {tc.name}")
        print(f"{'─' * 72}")

        torch._dynamo.reset()

        t0 = time.time()
        ok, summary = run_test(tc, verbose=args.verbose)
        elapsed = time.time() - t0

        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {summary}  ({elapsed:.1f}s)")
        results.append((tc.name, ok, summary, elapsed))

    # Final summary
    print(f"\n{'=' * 72}")
    print("  Summary (Backward Validation)")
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
