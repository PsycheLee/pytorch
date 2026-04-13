from __future__ import annotations

import torch

from .schema import ComparisonResult


_DTYPE_TOLERANCE_POLICY: dict[torch.dtype, tuple[float, float]] = {
    torch.bool: (0.0, 0.0),
    torch.uint8: (0.0, 0.0),
    torch.int8: (0.0, 0.0),
    torch.int16: (0.0, 0.0),
    torch.int32: (0.0, 0.0),
    torch.int64: (0.0, 0.0),
    torch.float16: (5e-3, 5e-3),
    torch.bfloat16: (1e-2, 1e-2),
    torch.float32: (1e-4, 1e-4),
    torch.float64: (1e-7, 1e-7),
    torch.complex64: (1e-4, 1e-4),
    torch.complex128: (1e-7, 1e-7),
}
_FALLBACK_TOLERANCE: tuple[float, float] = (1e-5, 1e-5)


class TensorComparator:
    """Compares reference and actual tensors, producing ComparisonResult.

    Tolerance is selected automatically based on the reference tensor dtype.
    Exact dtypes (bool / integers) use exact-match semantics.
    Floating / complex dtypes use dtype-specific atol / rtol.
    """

    def __init__(self, atol: float | None = None, rtol: float | None = None):
        self.atol = atol
        self.rtol = rtol

    @staticmethod
    def _is_exact_dtype(dtype: torch.dtype) -> bool:
        return dtype in {
            torch.bool,
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        }

    def _resolve_tolerance(self, dtype: torch.dtype) -> tuple[float, float]:
        if self.atol is not None and self.rtol is not None:
            return self.atol, self.rtol
        return _DTYPE_TOLERANCE_POLICY.get(dtype, _FALLBACK_TOLERANCE)

    @staticmethod
    def policy_summary() -> str:
        parts: list[str] = []
        ordered_dtypes = [
            torch.bool,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
            torch.complex64,
            torch.complex128,
            torch.uint8,
        ]
        for dtype in ordered_dtypes:
            if dtype in _DTYPE_TOLERANCE_POLICY:
                atol, rtol = _DTYPE_TOLERANCE_POLICY[dtype]
                parts.append(
                    f"{str(dtype).replace('torch.', '')}(atol={atol}, rtol={rtol})"
                )
        parts.append(
            f"fallback(atol={_FALLBACK_TOLERANCE[0]}, rtol={_FALLBACK_TOLERANCE[1]})"
        )
        return ", ".join(parts)

    @staticmethod
    def describe_tolerance_policy() -> str:
        return TensorComparator.policy_summary()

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

        total_elements = ref.numel()
        atol, rtol = self._resolve_tolerance(ref.dtype)

        if self._is_exact_dtype(ref.dtype):
            if actual.dtype != ref.dtype:
                actual_cmp = actual.to(ref.dtype)
            else:
                actual_cmp = actual

            ref_i = ref.to(torch.int64)
            actual_i = actual_cmp.to(torch.int64)
            diff = (ref_i - actual_i).abs().to(torch.float32)

            max_abs_diff = diff.max().item() if diff.numel() > 0 else 0.0
            mean_abs_diff = diff.mean().item() if diff.numel() > 0 else 0.0

            equal_mask = ref.eq(actual_cmp)
            passed = bool(equal_mask.all().item()) if equal_mask.numel() > 0 else True
            not_close = ~equal_mask

            num_mismatched = int(not_close.sum().item()) if not_close.numel() > 0 else 0
            mismatch_ratio = (
                num_mismatched / total_elements if total_elements > 0 else 0.0
            )

            if max_abs_diff == 0.0:
                max_rel_diff = 0.0
            else:
                max_rel_diff = float("inf")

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
                stride=list(ref.stride()),
                dtype=str(ref.dtype),
                atol=atol,
                rtol=rtol,
                kernel_name=kernel_name,
            )
        
        ref_f = ref.to(torch.float32) if not torch.is_complex(ref) else ref.to(torch.complex64)
        actual_f = (
            actual.to(torch.float32)
            if not torch.is_complex(actual)
            else actual.to(torch.complex64)
        )

        diff = (ref_f - actual_f).abs()
        max_abs_diff = diff.max().item() if diff.numel() > 0 else 0.0
        mean_abs_diff = diff.mean().item() if diff.numel() > 0 else 0.0

        denom = actual_f.abs().clamp(min=1e-12)
        max_rel_diff = (diff / denom).max().item() if diff.numel() > 0 else 0.0

        passed = bool(torch.allclose(ref_f, actual_f, atol=atol, rtol=rtol))
        not_close = ~torch.isclose(ref_f, actual_f, atol=atol, rtol=rtol)

        num_mismatched = int(not_close.sum().item()) if not_close.numel() > 0 else 0
        mismatch_ratio = (
            num_mismatched / total_elements if total_elements > 0 else 0.0
        )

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
            stride=list(ref.stride()),
            dtype=str(ref.dtype),
            atol=atol,
            rtol=rtol,
            kernel_name=kernel_name,
        )
