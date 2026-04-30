import argparse
import os

import torch
import torch_npu

"""
torch_npu TunableOp demo notes:

1) Auto patch mode (default):
   - Controlled by env TORCH_NPU_TUNABLEOP_AUTO_PATCH (default=1).
   - After tunable.enable(True), torch.mm/bmm/matmul/F.linear are intercepted.

2) Scoped patch mode (recommended for safer integration):
   - Set tunable.set_auto_patch_on_enable(False)
   - Use: with tunable.patch(): ... to limit interception scope.

This script uses explicit patch/unpatch to keep behavior deterministic.
"""


def _resolve_tunable_module():
    # Strict mode: only torch_npu exported path is accepted.
    if hasattr(torch, "npu") and hasattr(torch.npu, "tunable"):
        return torch.npu.tunable
    raise RuntimeError(
        "torch.npu.tunable is missing in current runtime. "
        "This usually means you are not running with the rebuilt torch_npu "
        "from the current source tree."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Demo for torch.npu.tunable on GEMM family ops.")
    parser.add_argument("--device", default="npu:0")
    parser.add_argument("--dtype", default="fp16", choices=["fp16", "bf16", "fp32"])
    parser.add_argument("--out-dir", default="./tmp_npu_tunable_demo")
    args = parser.parse_args()

    dtype_map = {
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
        "fp32": torch.float32,
    }
    dtype = dtype_map[args.dtype]
    device = args.device

    os.makedirs(args.out_dir, exist_ok=True)
    results_file = os.path.join(args.out_dir, "npu_tunable_results.csv")
    untuned_file = os.path.join(args.out_dir, "npu_tunable_untuned.csv")

    print(f"[demo] torch_npu module path: {getattr(torch_npu, '__file__', 'unknown')}")
    t = _resolve_tunable_module()
    t.enable(True)
    t.tuning_enable(True)
    t.record_untuned_enable(True)
    t.set_max_tuning_iterations(3)
    t.set_max_tuning_duration(20)
    t.set_filename(results_file, insert_device_ordinal=False)

    x = torch.randn(64, 128, device=device, dtype=dtype)
    w = torch.randn(96, 128, device=device, dtype=dtype)
    a = torch.randn(128, 64, device=device, dtype=dtype)
    b = torch.randn(64, 32, device=device, dtype=dtype)
    ba = torch.randn(8, 32, 64, device=device, dtype=dtype)
    bb = torch.randn(8, 64, 16, device=device, dtype=dtype)
    bias = torch.randn(96, device=device, dtype=dtype)

    # Patch torch ops so regular GEMM calls can go through tunable demo path.
    t.patch_torch_ops()

    # First run: tune and cache.
    _ = torch.mm(a, b)
    _ = torch.bmm(ba, bb)
    _ = torch.nn.functional.linear(x, w, bias)
    torch.npu.synchronize()

    t.write_untuned_file(untuned_file)
    t.write_file()

    print(f"[demo] results_file: {results_file}")
    print(f"[demo] untuned_file: {untuned_file}")
    print(f"[demo] tuned_results_count: {len(t.get_results())}")

    # Optional offline flow demonstration.
    t.enable(False)
    t.unpatch_torch_ops()
    load_stats = t.read_file(results_file)
    t.tune_gemm_in_file(untuned_file)
    print(f"[demo] reloaded_results_count: {len(t.get_results())}")
    print(f"[demo] load_stats: {load_stats}")


if __name__ == "__main__":
    main()
