import argparse
import os

import torch
import torch_npu
import torch.nn.functional as F


def run_mm(device: str, dtype: torch.dtype) -> None:
    a = torch.randn(128, 256, device=device, dtype=dtype)
    b = torch.randn(256, 64, device=device, dtype=dtype)
    _ = torch.mm(a, b)


def run_bmm(device: str, dtype: torch.dtype) -> None:
    a = torch.randn(16, 64, 128, device=device, dtype=dtype)
    b = torch.randn(16, 128, 32, device=device, dtype=dtype)
    _ = torch.bmm(a, b)


def run_linear(device: str, dtype: torch.dtype) -> None:
    x = torch.randn(64, 256, device=device, dtype=dtype)
    w = torch.randn(128, 256, device=device, dtype=dtype)
    bias = torch.randn(128, device=device, dtype=dtype)
    _ = F.linear(x, w, bias)


def dtype_from_name(name: str) -> torch.dtype:
    mapping = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }
    if name not in mapping:
        raise ValueError(f"Unsupported dtype: {name}")
    return mapping[name]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Trace GEMM-family ops on torch_npu with profiler."
    )
    parser.add_argument(
        "--device",
        default="npu:0",
        help='Device string, e.g. "npu:0".',
    )
    parser.add_argument(
        "--dtype",
        default="fp16",
        choices=["fp16", "bf16", "fp32"],
        help="Data type used for mm/bmm/linear.",
    )
    parser.add_argument(
        "--out",
        default="./tmp_npu_gemm_trace",
        help="Output directory for profiler traces.",
    )
    args = parser.parse_args()

    device = args.device
    dtype = dtype_from_name(args.dtype)
    out_dir = os.path.abspath(args.out)
    os.makedirs(out_dir, exist_ok=True)

    torch.manual_seed(0)
    torch.npu.set_device(device)

    # Warmup to reduce one-time initialization noise.
    for _ in range(2):
        run_mm(device, dtype)
        run_bmm(device, dtype)
        run_linear(device, dtype)
    torch.npu.synchronize()

    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        record_shapes=True,
        profile_memory=False,
        with_stack=False,
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(out_dir),
    ):
        run_mm(device, dtype)
        run_bmm(device, dtype)
        run_linear(device, dtype)
        torch.npu.synchronize()

    print(f"Trace written to: {out_dir}")
    print("Suggested keywords in trace viewer: mm, bmm, addmm, matmul, linear")


if __name__ == "__main__":
    main()
