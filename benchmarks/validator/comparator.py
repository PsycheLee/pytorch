from __future__ import annotations

import torch

from .schema import ComparisonResult


class TensorComparator:
    """Compares reference and actual tensors, producing ComparisonResult."""

    def __init__(self, atol: float = 1e-5, rtol: float = 1e-5):
        self.atol = atol
        self.rtol = rtol

    def compare(
        self,
        ref: torch.Tensor,
        actual: torch.Tensor,
        kernel_id: str,
        output_idx: int,
        ref_provider: str,
        kernel_name: str = "",
    ) -> ComparisonResult:
        if ref.device != actual.device:
            actual = actual.to(ref.device)
        ref_f = ref.float()
        actual_f = actual.float()

        diff = (ref_f - actual_f).abs()
        max_abs_diff = diff.max().item()
        mean_abs_diff = diff.mean().item()

        denom = actual_f.abs().clamp(min=1e-12)
        max_rel_diff = (diff / denom).max().item()

        passed = torch.allclose(ref_f, actual_f, atol=self.atol, rtol=self.rtol)

        not_close = ~torch.isclose(ref_f, actual_f, atol=self.atol, rtol=self.rtol)
        num_mismatched = int(not_close.sum().item())
        total_elements = ref_f.numel()
        mismatch_ratio = num_mismatched / total_elements if total_elements > 0 else 0.0

        return ComparisonResult(
            kernel_id=kernel_id,
            output_idx=output_idx,
            ref_provider=ref_provider,
            status="PASS" if passed else "FAIL",
            max_abs_diff=max_abs_diff,
            mean_abs_diff=mean_abs_diff,
            max_rel_diff=max_rel_diff,
            num_mismatched=num_mismatched,
            total_elements=total_elements,
            mismatch_ratio=mismatch_ratio,
            shape=list(ref.shape),
            dtype=str(ref.dtype),
            atol=self.atol,
            rtol=self.rtol,
            kernel_name=kernel_name,
        )
