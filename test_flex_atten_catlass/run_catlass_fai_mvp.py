"""Smoke test for the FlexAttention -> CATLASS FAI MVP path.

Run inside the prepared NPU Docker image after building torch_npu from source.
This script intentionally does not install dependencies or mutate the server
environment. It expects the Python environment to import torch and torch_npu.
"""

from __future__ import annotations

import os

os.environ.setdefault("TORCHINDUCTOR_NPU_CATLASS_DIR", "/home/whzhang/catlass-flexatten")

try:
    import torch
    import torch_npu  # noqa: F401
    from torch.nn.attention.flex_attention import flex_attention
except Exception as exc:  # pragma: no cover - diagnostic script
    raise SystemExit(
        "Failed to import torch/torch_npu. Build torch_npu first and make sure "
        "the runtime Python environment has required dependencies such as numpy. "
        f"Original error: {exc!r}"
    ) from exc


B, H, S, D = 1, 2, 128, 128
DEVICE = "npu"
DTYPE = torch.float16


def make_token_major() -> torch.Tensor:
    base = torch.randn(S, H, D, device=DEVICE, dtype=DTYPE)
    view = base.permute(1, 0, 2).unsqueeze(0)
    expected_stride = (H * S * D, D, H * D, 1)
    assert view.shape == (B, H, S, D)
    assert view.stride() == expected_stride, (view.stride(), expected_stride)
    return view


def main() -> None:
    torch.manual_seed(0)
    q = make_token_major()
    k = make_token_major()
    v = make_token_major()

    compiled = torch.compile(flex_attention, fullgraph=True, dynamic=False)
    out = compiled(q, k, v, kernel_options={"BACKEND": "CATLASS_FAI"})
    ref = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    torch.npu.synchronize()

    diff = (out - ref).abs().max().item()
    print("out shape:", tuple(out.shape), "stride:", tuple(out.stride()))
    print("max_abs_diff:", diff)
    torch.testing.assert_close(out, ref, rtol=5e-2, atol=5e-2)
    print("CATLASS FAI MVP smoke test passed")


if __name__ == "__main__":
    main()
