"""FineCat CTR model backward (training) precision validation test suite.

Tests kernel-level precision validation for BOTH forward and backward
kernels using CTR recommendation models with loss.backward().

Usage:
    python test_ctr_train.py              # run all tests
    python test_ctr_train.py --verbose    # show full reports
    python test_ctr_train.py --select 3   # run only test #3
"""

import argparse
import sys
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np
if not hasattr(np, 'long'):
    np.long = np.int64
if not hasattr(np, 'int'):
    np.int = np.int64

import torch
import torch.nn as nn

sys.path.insert(0, "/data/coding/torch_npu_old/benchmarks/CTR_Algorithm/pytorch")

import validator


# ============================================================
# Shared configuration
# ============================================================

FIELDS = np.array([10, 8, 5, 20, 15, 6, 12, 8, 5, 10,
                   20, 15, 4, 4, 10, 5, 6, 8, 4, 5, 8, 6],
                  dtype=np.int64)

BATCH_SIZE = 16
NUM_FIELDS = len(FIELDS)


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _make_input():
    dev = _device()
    x = torch.zeros(BATCH_SIZE, NUM_FIELDS, dtype=torch.long, device=dev)
    for i, card in enumerate(FIELDS):
        x[:, i] = torch.randint(0, int(card), (BATCH_SIZE,), device=dev)
    return x


def _bce_loss(out):
    """BCELoss against random binary labels — CTR models output probabilities."""
    target = torch.randint(0, 2, out.shape, dtype=out.dtype, device=out.device)
    return nn.functional.binary_cross_entropy(out, target)


# ============================================================
# Model builders — training mode (NO .eval())
# ============================================================

def build_lr():
    from model.LR import LogisticRegression
    return LogisticRegression(feature_fields=FIELDS).to(_device())


def build_fm():
    from model.FM import FactorizationMachine
    return FactorizationMachine(feature_fields=FIELDS, embed_dim=8).to(_device())


def build_deepfm():
    from model.DeepFM import DeepFM
    return DeepFM(feature_fields=FIELDS, embed_dim=8,
                  mlp_dims=(32, 16), dropout=0.0).to(_device())


def build_dcn():
    from model.DCN import DeepCrossNet
    return DeepCrossNet(feature_fields=FIELDS, embed_dim=8,
                        num_layers=2, mlp_dims=(32, 16),
                        dropout=0.0).to(_device())


def build_pnn_inner():
    from model.PNN import PNN
    return PNN(feature_fields=FIELDS, embed_dim=8,
               mlp_dims=(32, 16), dropout=0.0,
               method='inner').to(_device())


def build_xdeepfm():
    from model.xDeepFM import xDeepFM
    return xDeepFM(feature_fields=FIELDS, embed_dim=8,
                   mlp_dims=(32, 16), dropout=0.0,
                   cross_layer_sizes=(16, 16),
                   split_half=False).to(_device())


def build_autoint():
    from model.AutoInt import AutoIntNet
    return AutoIntNet(feature_fields=FIELDS, embed_dim=8,
                      head_num=2, attn_layers=2,
                      mlp_dims=(32, 16), dropout=0.0).to(_device())


def build_dcnv2_mix():
    from model.DCNv2 import DeepCrossNetv2
    return DeepCrossNetv2(feature_fields=FIELDS, embed_dim=8,
                          layer_num=2, mlp_dims=(32, 16),
                          dropout=0.0, cross_method='Mix').to(_device())


def build_dcnv2_matrix():
    from model.DCNv2 import DeepCrossNetv2
    return DeepCrossNetv2(feature_fields=FIELDS, embed_dim=8,
                          layer_num=2, mlp_dims=(32, 16),
                          dropout=0.0, cross_method='Matrix').to(_device())


def build_afn():
    from model.AFN import AFN
    return AFN(feature_fields=FIELDS, embed_size=8,
               hidden_size=32, mlp_dims=[64, 32],
               dropout=0.0).to(_device())


def build_difm():
    from model.DIFM import DIFM
    return DIFM(feature_fields=FIELDS, embed_size=8,
                head_num=2, mlp_dims=[64, 32],
                dropout=0.0).to(_device())


def build_fibinet():
    from model.FiBiNET import FiBiNET
    small_fields = np.array([10, 8, 5, 20, 15, 6, 12, 8], dtype=np.int64)
    return FiBiNET(feature_fields=small_fields, embed_dim=8,
                   reduction_ratio=2, pooling='mean',
                   mlp_dims=(64, 32), dropout=0.0).to(_device())


def _make_fibinet_input():
    small_fields = np.array([10, 8, 5, 20, 15, 6, 12, 8], dtype=np.int64)
    dev = _device()
    x = torch.zeros(BATCH_SIZE, len(small_fields), dtype=torch.long, device=dev)
    for i, card in enumerate(small_fields):
        x[:, i] = torch.randint(0, int(card), (BATCH_SIZE,), device=dev)
    return x


def build_din():
    from model.DIN import DeepInterestNet
    feature_dim = 50
    return DeepInterestNet(feature_dim=feature_dim, embed_dim=8,
                           mlp_dims=[32, 16], dropout=0.0).to(_device())


def _make_din_input():
    dev = _device()
    seq_len = 10
    vocab = 50
    hist = torch.randint(1, vocab, (BATCH_SIZE, seq_len), device=dev)
    for i in range(BATCH_SIZE):
        pad_start = torch.randint(3, seq_len, (1,)).item()
        hist[i, pad_start:] = 0
    target = torch.randint(1, vocab, (BATCH_SIZE, 1), device=dev)
    return torch.cat([hist, target], dim=1).long()


def build_onn():
    from model.ONN import ONN
    small_fields = np.array([10, 8, 5, 12, 6], dtype=np.int64)
    return ONN(feature_fields=small_fields, embed_dim=8,
               mlp_dims=[32, 16], dropout=0.0).to(_device())


def _make_onn_input():
    small_fields = np.array([10, 8, 5, 12, 6], dtype=np.int64)
    dev = _device()
    x = torch.zeros(BATCH_SIZE, len(small_fields), dtype=torch.long, device=dev)
    for i, card in enumerate(small_fields):
        x[:, i] = torch.randint(0, int(card), (BATCH_SIZE,), device=dev)
    return x


# ============================================================
# Test Harness
# ============================================================

@dataclass
class TestCase:
    name: str
    build_model: Callable
    build_input: Callable
    loss_fn: Callable = _bce_loss
    atol: float = 1e-3
    rtol: float = 1e-3


TESTS: list[TestCase] = [
    TestCase(
        name="1. LR (backward)",
        build_model=build_lr,
        build_input=_make_input,
    ),
    TestCase(
        name="2. FM (backward)",
        build_model=build_fm,
        build_input=_make_input,
    ),
    TestCase(
        name="3. DeepFM (backward, train mode)",
        build_model=build_deepfm,
        build_input=_make_input,
    ),
    TestCase(
        name="4. DCN (backward)",
        build_model=build_dcn,
        build_input=_make_input,
    ),
    TestCase(
        name="5. xDeepFM (backward)",
        build_model=build_xdeepfm,
        build_input=_make_input,
    ),
    TestCase(
        name="6. AutoInt (backward)",
        build_model=build_autoint,
        build_input=_make_input,
    ),
    TestCase(
        name="7. DCNv2-Mix (backward)",
        build_model=build_dcnv2_mix,
        build_input=_make_input,
    ),
    TestCase(
        name="8. DCNv2-Matrix (backward)",
        build_model=build_dcnv2_matrix,
        build_input=_make_input,
    ),
    TestCase(
        name="9. AFN (backward)",
        build_model=build_afn,
        build_input=_make_input,
    ),
    TestCase(
        name="10. DIFM (backward)",
        build_model=build_difm,
        build_input=_make_input,
    ),
    TestCase(
        name="11. DIN (backward)",
        build_model=build_din,
        build_input=_make_din_input,
    ),
    TestCase(
        name="12. FiBiNET (backward)",
        build_model=build_fibinet,
        build_input=_make_fibinet_input,
    ),
    TestCase(
        name="13. ONN (backward)",
        build_model=build_onn,
        build_input=_make_onn_input,
    ),
    TestCase(
        name="14. PNN-Inner (backward)",
        build_model=build_pnn_inner,
        build_input=_make_input,
    ),
]


def run_test(tc: TestCase, verbose: bool = False) -> tuple[bool, str]:
    """Run a single backward validation test. Returns (passed, summary_line)."""
    model = tc.build_model()
    model.train()
    x = tc.build_input()

    reporters = [] if not verbose else None

    try:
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
    parser = argparse.ArgumentParser(description="FineCat CTR backward validation test suite")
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
    print("  FineCat CTR Backward Validation Test Suite")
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
    print("  Summary (CTR Backward Validation)")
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
