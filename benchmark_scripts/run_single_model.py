#!/usr/bin/env python3
"""
Run a single model test in isolation. Each model runs in its own process
to avoid NPU hardware state corruption. Supports precision comparison
between eager and inductor compiled modes.

Features:
- Multi-dtype support: fp32, fp16, bf16
- Performance benchmarking: eager vs inductor
- Metrics: compile time, first run, warm runs, throughput
- Auto-select idle NPU device
"""
import os
import sys
import json
import time
import signal
import tempfile
import subprocess
import re
import traceback

def get_idle_npu_device():
    """Query npu-smi info and select the idle NPU device with lowest memory usage."""
    try:
        result = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=10)
        output = result.stdout

        # Parse memory usage for each device
        # Format: | 0     910B4               | OK            | 98.6        52                0    / 0             |
        #         | 0                         | 0000:C1:00.0  | 0           0    / 0          6641 / 32768         |
        devices = []
        lines = output.split('\n')
        for i, line in enumerate(lines):
            if 'HBM-Usage' in line or 'Memory-Usage' in line:
                # Next line has the actual usage
                if i + 1 < len(lines):
                    next_line = lines[i + 1]
                    # Extract device ID and memory usage
                    match = re.search(r'\| (\d+)\s+\d+\s+\|', line)
                    if match:
                        device_id = int(match.group(1))
                        # Extract memory usage (e.g., "6641 / 32768")
                        mem_match = re.search(r'(\d+)\s*/\s*(\d+)', next_line)
                        if mem_match:
                            used_mem = int(mem_match.group(1))
                            total_mem = int(mem_match.group(2))
                            devices.append((device_id, used_mem, total_mem))

        if devices:
            # Sort by used memory (ascending) and select the idle one
            devices.sort(key=lambda x: x[1])
            selected_device = devices[0][0]
            print(f"[INFO] Selected NPU device {selected_device} (memory: {devices[0][1]}/{devices[0][2]} MB)")
            return selected_device
    except Exception as e:
        print(f"[WARNING] Failed to query npu-smi info: {e}, using default device 0")

    return 0  # Default to device 0

# Select idle NPU device before setting environment
selected_device = get_idle_npu_device()

# Set environment BEFORE importing torch
os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(selected_device)
os.environ["PYTORCH_NPU_DISABLE_SYNC"] = "0"
os.environ["ASCEND_LAUNCH_BLOCKING"] = "1"
os.environ["ASCEND_GLOBAL_MEM_LIMIT"] = "0.9"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""
# os.environ["TORCHINDUCTOR_COMPILE_THREADS"] = "4"   # 例如设为 4

import torch
import torch_npu
import torch_npu._inductor
# Dtype mapping
DTYPE_MAP = {
    "fp32": torch.float32,
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
}

# Benchmark configuration
WARMUP_RUNS = 5
BENCH_RUNS = 10

# ============================================================================
# Model-Specific Tolerance Configuration (adapted from torchbench/timm)
# ============================================================================

# Torchbench models requiring higher tolerance (1e-2)
TORCHBENCH_HIGHER_TOLERANCE = {
    "alexnet", "attention_is_all_you_need_pytorch", "densenet121",
    "hf_Albert", "vgg16", "mobilenet_v3_large", "nvidia_deeprecommender",
}

# Torchbench models requiring even higher tolerance (8e-2)
TORCHBENCH_EVEN_HIGHER_TOLERANCE = {
    "soft_actor_critic", "tacotron2", "yolov3",
    "timm_efficientdet", "timm_efficientnet", "squeezenet1_1",
}

# Torchbench models requiring higher tolerance for FP16 (1e-2)
TORCHBENCH_HIGHER_TOLERANCE_FP16 = {
    "doctr_reco_predictor", "drq", "hf_Whisper",
}

# Torchbench models requiring higher tolerance for BF16 (1e-2)
TORCHBENCH_HIGHER_TOLERANCE_BF16 = {
    "doctr_reco_predictor", "drq", "hf_Whisper",
}

# Models requiring larger multiplier for smaller tensor
TORCHBENCH_LARGER_MULTIPLIER = {
    "yolov3", "timm_efficientnet",
}

# TIMM models requiring higher tolerance (4e-2 for training, 1e-2 for inference)
TIMM_HIGHER_TOLERANCE = {
    "fbnetv3_b", "gmixer_24_224", "hrnet_w18", "inception_v3",
    "mixer_b16_224", "mobilenetv3_large_100", "sebotnet33ts_256",
    "selecsls42b", "convnext_base",
}

# TIMM models requiring higher tolerance for AMP mode
TIMM_HIGHER_TOLERANCE_AMP = {
    "poolformer_m36",
}

# TIMM models requiring even higher tolerance (8e-2)
TIMM_EVEN_HIGHER_TOLERANCE = {
    "levit_128", "sebotnet33ts_256", "beit_base_patch16_224", "cspdarknet53",
}

# TIMM models requiring larger multiplier for smaller tensor
TIMM_LARGER_MULTIPLIER = {
    "inception_v3", "mobilenetv3_large_100", "cspdarknet53",
}


def get_tolerance(suite, model_name, dtype, is_training=False):
    """
    Get tolerance for accuracy comparison based on model, dtype, and mode.

    Returns:
        tuple: (tolerance_abs, tolerance_cos, use_larger_multiplier)

    Tolerance levels:
        - Default: 1e-3 (inference), 1e-2 (training)
        - Higher: 1e-2
        - Even higher: 8e-2
    """
    use_larger_multiplier = False

    if suite == "torchbench":
        # Default tolerance
        if is_training:
            tolerance = 1e-3  # Training on CUDA/XPU
        else:
            tolerance = 1e-4  # Inference default

        # Check dtype-specific tolerances
        if dtype == "fp16":
            if model_name in TORCHBENCH_HIGHER_TOLERANCE_FP16:
                tolerance = 1e-2
            elif model_name in TORCHBENCH_EVEN_HIGHER_TOLERANCE:
                tolerance = 8e-2
            elif model_name in TORCHBENCH_HIGHER_TOLERANCE:
                tolerance = 1e-3
        elif dtype == "bf16":
            if model_name in TORCHBENCH_HIGHER_TOLERANCE_BF16:
                tolerance = 1e-2
            elif model_name in TORCHBENCH_EVEN_HIGHER_TOLERANCE:
                tolerance = 8e-2
            elif model_name in TORCHBENCH_HIGHER_TOLERANCE:
                tolerance = 1e-3
        else:  # fp32
            if model_name in TORCHBENCH_EVEN_HIGHER_TOLERANCE:
                tolerance = 8e-2
            elif model_name in TORCHBENCH_HIGHER_TOLERANCE:
                tolerance = 1e-3

        # Check if larger multiplier needed
        if model_name in TORCHBENCH_LARGER_MULTIPLIER:
            use_larger_multiplier = True

    elif suite == "timm":
        # Default tolerance
        if is_training:
            tolerance = 1e-2
        else:
            tolerance = 1e-3

        # Check model-specific tolerances
        if is_training:
            if model_name in TIMM_EVEN_HIGHER_TOLERANCE:
                tolerance = 8e-2
            elif model_name in TIMM_HIGHER_TOLERANCE:
                tolerance = 4e-2
        else:
            # Inference mode
            if model_name in TIMM_EVEN_HIGHER_TOLERANCE:
                tolerance = 8e-2
            elif model_name in TIMM_HIGHER_TOLERANCE:
                tolerance = 1e-2

        # Check if larger multiplier needed
        if model_name in TIMM_LARGER_MULTIPLIER:
            use_larger_multiplier = True

    elif suite == "huggingface":
        # HuggingFace models use default tolerance
        tolerance = 1e-3 if not is_training else 1e-2

    else:
        tolerance = 1e-3 if not is_training else 1e-2

    # Cosine similarity threshold (consistent across all models)
    tolerance_cos = 0.999

    return tolerance, tolerance_cos, use_larger_multiplier

def move_to_device(obj, device):
    """Recursively move tensors to device."""
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    elif isinstance(obj, dict):
        return {k: move_to_device(v, device) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return type(obj)(move_to_device(v, device) for v in obj)
    return obj


def copy_inputs(obj):
    """Recursively deep copy input tensors to prevent inplace modification issues and ensure contiguous memory."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().clone()
    elif isinstance(obj, dict):
        return {k: copy_inputs(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return type(obj)(copy_inputs(v) for v in obj)
    return obj


def convert_dtype(obj, dtype):
    """Recursively convert tensors to specified dtype."""
    if isinstance(obj, torch.Tensor):
        # print(obj.dtype, obj.dtype.is_floating_point)
        # Only convert floating point tensors
        if obj.dtype.is_floating_point:
            return obj.to(dtype)
        return obj
    elif isinstance(obj, dict):
        return {k: convert_dtype(v, dtype) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return type(obj)(convert_dtype(v, dtype) for v in obj)
    return obj


def convert_model_dtype(model, dtype):
    """Convert model parameters to specified dtype."""
    for param in model.parameters():
        # print("param", param.dtype, param.dtype.is_floating_point())
        if param.is_floating_point():
            param.data = param.data.to(dtype)
    for buffer in model.buffers():
        # print("buffer", buffer, param.dtype.is_floating_point())
        if buffer.is_floating_point():
            buffer.data = buffer.data.to(dtype)
    return model


def timm_forward(model, inputs, mode="eager", dtype=torch.float32, warmup=WARMUP_RUNS, bench=BENCH_RUNS, inductor_backend="triton"):
    """
    Benchmark forward pass with warmup and multiple runs.

    Returns:
        dict with compile_time, first_run_time, avg_time, min_time, max_time, throughput
    """
    results = {
        "compile_time": 0.0,
        "first_run_time": 0.0,
        "avg_time": 0.0,
        "min_time": float("inf"),
        "max_time": 0.0,
        "throughput": 0.0,  # runs per second
        "times": [],
    }

    if mode == "inductor":
        # Create compiled model (lazy compilation - actual compilation happens on first run)
        if inductor_backend == "triton":
            compiled_model = torch.compile(model, backend="inductor", mode="reduce-overhead")
        else:
            # Support dvm and mlir backends
            compiled_model = torch.compile(model, backend="inductor", options={"npu_backend": inductor_backend})
        model = compiled_model

        # Measure compilation time using torch._dynamo.utils.compile_times()
        # Copy inputs to prevent modifiecation during compilation
        torch._dynamo.reset()
        with torch.no_grad():
            _ = model(copy_inputs(inputs))
        results["compile_time"] = torch._dynamo.utils.compile_times()  # Store as string directly
    else:
        # Eager mode warmup - copy inputs for each run
        for _ in range(warmup):
            with torch.no_grad():
                _ = model(copy_inputs(inputs))
            torch.npu.synchronize()

        # Eager mode benchmark - copy inputs for each run
        times = []
        timer_stream = torch_npu.npu.Stream()
        for i in range(bench):
            with torch_npu.npu.stream(timer_stream):
                start_event = torch_npu.npu.Event(enable_timing=True)
                end_event = torch_npu.npu.Event(enable_timing=True)
                start_event.record()

                with torch.no_grad():
                    output = model(copy_inputs(inputs))

                end_event.record()

            timer_stream.synchronize()
            elapsed_ms = start_event.elapsed_time(end_event)
            times.append(elapsed_ms)

        results["first_run_time"] = times[0] if times else 0.0
        results["avg_time"] = sum(times) / len(times) if times else 0.0
        results["min_time"] = min(times) if times else 0.0
        results["max_time"] = max(times) if times else 0.0
        results["throughput"] = bench / sum(times) * 1000 if times and sum(times) > 0 else 0.0
        results["times"] = times

        return results, output

    # Warmup runs (after compilation) - copy inputs for each run
    for _ in range(warmup):
        with torch.no_grad():
            _ = model(copy_inputs(inputs))
        torch.npu.synchronize()

    # Benchmark runs - copy inputs for each run (outside timing)
    times = []
    timer_stream = torch_npu.npu.Stream()
    for i in range(bench):
        # Copy inputs BEFORE timing starts
        bench_inputs = copy_inputs(inputs)

        with torch_npu.npu.stream(timer_stream):
            # 创建事件对，并直接记录
            start_event = torch_npu.npu.Event(enable_timing=True)
            end_event = torch_npu.npu.Event(enable_timing=True)
            start_event.record()

            # 执行推理
            with torch.no_grad():
                # with torch.autocast(device_type='npu', dtype=dtype):

                output = model(bench_inputs)


            end_event.record()

        # 同步独立计时流，不影响其他计算
        timer_stream.synchronize()
        elapsed_ms = start_event.elapsed_time(end_event)
        times.append(elapsed_ms)

    results["first_run_time"] = times[0] if times else 0.0
    results["avg_time"] = sum(times) / len(times) if times else 0.0
    results["min_time"] = min(times) if times else 0.0
    results["max_time"] = max(times) if times else 0.0
    results["throughput"] = bench / sum(times) * 1000 if times and sum(times) > 0 else 0.0
    results["times"] = times

    return results, output

def benchmark_forward(model, inputs, mode="eager", dtype=torch.float32, warmup=WARMUP_RUNS, bench=BENCH_RUNS, inductor_backend="triton"):
    """
    Benchmark forward pass with warmup and multiple runs.

    Returns:
        dict with compile_time, first_run_time, avg_time, min_time, max_time, throughput
    """
    results = {
        "compile_time": 0.0,
        "first_run_time": 0.0,
        "avg_time": 0.0,
        "min_time": float("inf"),
        "max_time": 0.0,
        "throughput": 0.0,  # runs per second
        "times": [],
    }

    if mode == "inductor":
        # Create compiled model (lazy compilation - actual compilation happens on first run)
        if inductor_backend == "triton":
            compiled_model = torch.compile(model, backend="inductor", mode="reduce-overhead")
        else:
            # Support dvm and mlir backends
            compiled_model = torch.compile(model, backend="inductor", options={"npu_backend": inductor_backend})
        model = compiled_model

        # Measure compilation time using torch._dynamo.utils.compile_times()
        # Copy inputs to prevent modification during compilation
        torch._dynamo.reset()
        compile_inputs = copy_inputs(inputs)
        with torch.no_grad():
            if isinstance(compile_inputs, dict):
                _ = model(**compile_inputs)
            else:
                _ = model(*compile_inputs)

        results["compile_time"] = torch._dynamo.utils.compile_times()  # Store as string directly
    else:
        # Eager mode warmup
        for _ in range(warmup):
            with torch.no_grad():
                if isinstance(inputs, dict):
                    _ = model(**inputs)
                else:
                    _ = model(*inputs)
            torch.npu.synchronize()

        # Eager mode benchmark - copy inputs outside timing
        times = []
        timer_stream = torch_npu.npu.Stream()
        for i in range(bench):
            # Copy inputs BEFORE timing starts
            bench_inputs = copy_inputs(inputs)

            with torch_npu.npu.stream(timer_stream):
                start_event = torch_npu.npu.Event(enable_timing=True)
                end_event = torch_npu.npu.Event(enable_timing=True)
                start_event.record()

                with torch.no_grad():
                    if isinstance(bench_inputs, dict):
                        output = model(**bench_inputs)
                    else:
                        output = model(*bench_inputs)

                end_event.record()

            timer_stream.synchronize()
            elapsed_ms = start_event.elapsed_time(end_event)
            times.append(elapsed_ms)

        results["first_run_time"] = times[0] if times else 0.0
        results["avg_time"] = sum(times) / len(times) if times else 0.0
        results["min_time"] = min(times) if times else 0.0
        results["max_time"] = max(times) if times else 0.0
        results["throughput"] = bench / sum(times) * 1000 if times and sum(times) > 0 else 0.0
        results["times"] = times

        return results, output

    # Warmup runs (after compilation)
    for _ in range(warmup):
        with torch.no_grad():
            if isinstance(inputs, dict):
                _ = model(**inputs)
            else:
                _ = model(*inputs)
        torch.npu.synchronize()

    # Benchmark runs - copy inputs outside timing
    times = []
    timer_stream = torch_npu.npu.Stream()
    for i in range(bench):
        # Copy inputs BEFORE timing starts
        bench_inputs = copy_inputs(inputs)

        with torch_npu.npu.stream(timer_stream):
            # 创建事件对，并直接记录
            start_event = torch_npu.npu.Event(enable_timing=True)
            end_event = torch_npu.npu.Event(enable_timing=True)
            start_event.record()

            # 执行推理
            with torch.no_grad():
                # with torch.autocast(device_type='npu', dtype=dtype):
                    if isinstance(bench_inputs, dict):
                        output = model(**bench_inputs)
                    else:
                        output = model(*bench_inputs)

            end_event.record()

        # 同步独立计时流，不影响其他计算
        timer_stream.synchronize()
        elapsed_ms = start_event.elapsed_time(end_event)
        times.append(elapsed_ms)

    results["first_run_time"] = times[0] if times else 0.0
    results["avg_time"] = sum(times) / len(times) if times else 0.0
    results["min_time"] = min(times) if times else 0.0
    results["max_time"] = max(times) if times else 0.0
    results["throughput"] = bench / sum(times) * 1000 if times and sum(times) > 0 else 0.0
    results["times"] = times

    return results, output

def compute_relative_error(ref, res):
    """
    Compute relative error using the same formula as torchbench/timm:
    t = torch.abs(ref - res) / (1 + torch.abs(ref))

    This formula is more stable than simple relative error for values near zero.
    """
    if isinstance(ref, (list, tuple, torch.nn.ParameterList, torch.Size)):
        results = []
        for refi, resi in zip(ref, res):
            results.extend(compute_relative_error(refi, resi))
        return results
    elif isinstance(ref, dict):
        results = []
        for k in ref.keys():
            results.extend(compute_relative_error(ref[k], res[k]))
        return results
    elif isinstance(ref, torch.Tensor):
        res = res.to(ref.device)
        t = torch.abs(ref - res) / (1 + torch.abs(ref))
        return t.flatten().to(torch.float32).tolist()
    return []


def aggregate_children_metrics(children):
    """
    Aggregate metrics from children results for complex outputs.

    Args:
        children: dict or list of child results with metrics

    Returns:
        dict with aggregated metrics:
        - overall_status: PASS/FAIL
        - pass_count: number of passing children
        - fail_count: number of failing children
        - total_count: total number of children
        - aggregated_metrics: combined metrics across all children
    """
    pass_count = 0
    fail_count = 0
    all_max_abs_diffs = []
    all_mean_abs_diffs = []
    all_max_rel_errors = []
    all_mean_rel_errors = []
    all_cosine_sims = []

    def process_child(child):
        nonlocal pass_count, fail_count
        if isinstance(child, dict):
            status = child.get("status")
            if status == "PASS":
                pass_count += 1
            elif status == "FAIL":
                fail_count += 1

            # Extract metrics if present
            metrics = child.get("metrics", {})
            if metrics:
                if metrics.get("max_abs_diff") is not None:
                    all_max_abs_diffs.append(metrics["max_abs_diff"])
                if metrics.get("mean_abs_diff") is not None:
                    all_mean_abs_diffs.append(metrics["mean_abs_diff"])
                if metrics.get("max_rel_error") is not None:
                    all_max_rel_errors.append(metrics["max_rel_error"])
                if metrics.get("mean_rel_error") is not None:
                    all_mean_rel_errors.append(metrics["mean_rel_error"])
                if metrics.get("cosine_sim") is not None:
                    all_cosine_sims.append(metrics["cosine_sim"])

            # Recurse into nested children
            if "children" in child:
                process_child(child["children"])

    if isinstance(children, dict):
        for key, value in children.items():
            process_child(value)
    elif isinstance(children, list):
        for child in children:
            process_child(child)

    total_count = pass_count + fail_count

    # Compute aggregated metrics
    aggregated_metrics = {}
    if all_max_abs_diffs:
        aggregated_metrics["max_abs_diff"] = max(all_max_abs_diffs)
        aggregated_metrics["mean_abs_diff"] = sum(all_mean_abs_diffs) / len(all_mean_abs_diffs)
    if all_max_rel_errors:
        aggregated_metrics["max_rel_error"] = max(all_max_rel_errors)
        aggregated_metrics["mean_rel_error"] = sum(all_mean_rel_errors) / len(all_mean_rel_errors)
    if all_cosine_sims:
        aggregated_metrics["min_cosine_sim"] = min(all_cosine_sims)
        aggregated_metrics["mean_cosine_sim"] = sum(all_cosine_sims) / len(all_cosine_sims)

    return {
        "overall_status": "PASS" if fail_count == 0 else "FAIL",
        "pass_count": pass_count,
        "fail_count": fail_count,
        "total_count": total_count,
        "aggregated_metrics": aggregated_metrics
    }


def compare_outputs(out_eager, out_compiled, tolerance_abs=1e-3, tolerance_cos=0.999, use_larger_multiplier=False):
    """
    Recursively compare two outputs (tensors, tuples, dicts, ModelOutput, etc.).
    Returns a dict with status and metrics.

    Metrics:
        - max_abs_diff: Maximum absolute difference
        - mean_abs_diff: Mean absolute difference
        - max_rel_error: Maximum relative error (torchbench/timm formula)
        - mean_rel_error: Mean relative error
        - std_rel_error: Standard deviation of relative error
        - cosine_sim: Cosine similarity
    """
    if isinstance(out_eager, torch.Tensor) and isinstance(out_compiled, torch.Tensor):
        # Move to CPU for safe comparison and avoid device memory
        eager_cpu = out_eager.detach().cpu()
        compiled_cpu = out_compiled.detach().cpu()
        if eager_cpu.shape != compiled_cpu.shape:
            return {
                "status": "FAIL",
                "reason": "shape_mismatch",
                "eager_shape": list(eager_cpu.shape),
                "compiled_shape": list(compiled_cpu.shape)
            }

        # Calculate absolute difference metrics
        abs_diff = torch.abs(eager_cpu - compiled_cpu).float()
        max_abs_diff = float(abs_diff.max())
        mean_abs_diff = float(abs_diff.mean())

        # Calculate relative error metrics (torchbench/timm formula)
        # t = torch.abs(ref - res) / (1 + torch.abs(ref))
        rel_error = torch.abs(eager_cpu - compiled_cpu) / (1 + torch.abs(eager_cpu))
        rel_error_flat = rel_error.flatten().float()
        max_rel_error = float(rel_error_flat.max())
        mean_rel_error = float(rel_error_flat.mean())
        std_rel_error = float(rel_error_flat.std())

        # Cosine similarity (flatten)
        eager_flat = eager_cpu.flatten().float()
        compiled_flat = compiled_cpu.flatten().float()
        dot = torch.dot(eager_flat, compiled_flat)
        norm_eager = torch.norm(eager_flat)
        norm_compiled = torch.norm(compiled_flat)
        if norm_eager == 0 or norm_compiled == 0:
            cosine_sim = 1.0 if (norm_eager == norm_compiled) else 0.0
        else:
            cosine_sim = float((dot / (norm_eager * norm_compiled)).item())

        # Apply larger multiplier for smaller tensors if needed
        effective_tolerance = tolerance_abs
        if use_larger_multiplier:
            # Scale tolerance based on tensor size (similar to torchbench)
            tensor_size = eager_cpu.numel()
            if tensor_size < 1024:
                effective_tolerance *= 10
            elif tensor_size < 10240:
                effective_tolerance *= 3

        # Pass if both absolute difference and cosine similarity are within tolerance
        status = "PASS" if (max_abs_diff <= effective_tolerance and cosine_sim >= tolerance_cos) else "FAIL"

        return {
            "status": status,
            "metrics": {
                "max_abs_diff": max_abs_diff,
                "mean_abs_diff": mean_abs_diff,
                "max_rel_error": max_rel_error,
                "mean_rel_error": mean_rel_error,
                "std_rel_error": std_rel_error,
                "cosine_sim": cosine_sim,
            },
            "tolerance": {
                "abs_tolerance": tolerance_abs,
                "cos_tolerance": tolerance_cos,
                "effective_tolerance": effective_tolerance,
                "use_larger_multiplier": use_larger_multiplier,
            }
        }
    elif isinstance(out_eager, (list, tuple)) and isinstance(out_compiled, (list, tuple)):
        if len(out_eager) != len(out_compiled):
            return {"status": "FAIL", "reason": "length_mismatch", "len_eager": len(out_eager), "len_compiled": len(out_compiled)}
        results = []
        all_pass = True
        for i, (e, c) in enumerate(zip(out_eager, out_compiled)):
            res = compare_outputs(e, c, tolerance_abs, tolerance_cos, use_larger_multiplier)
            results.append({"index": i, **res})
            if res.get("status") == "FAIL":
                all_pass = False

        # Add aggregated metrics for complex outputs
        aggregated = aggregate_children_metrics(results)

        return {
            "status": "PASS" if all_pass else "FAIL",
            "output_type": "list",
            "length": len(out_eager),
            "children": results,
            "aggregated": aggregated
        }
    elif isinstance(out_eager, dict) and isinstance(out_compiled, dict):
        keys_eager = set(out_eager.keys())
        keys_compiled = set(out_compiled.keys())
        if keys_eager != keys_compiled:
            return {"status": "FAIL", "reason": "key_mismatch", "eager_keys": list(keys_eager), "compiled_keys": list(keys_compiled)}
        results = {}
        all_pass = True
        for key in keys_eager:
            res = compare_outputs(out_eager[key], out_compiled[key], tolerance_abs, tolerance_cos, use_larger_multiplier)
            results[key] = res
            if res.get("status") == "FAIL":
                all_pass = False

        # Add aggregated metrics for complex outputs
        aggregated = aggregate_children_metrics(results)

        return {
            "status": "PASS" if all_pass else "FAIL",
            "output_type": "dict",
            "keys": list(keys_eager),
            "children": results,
            "aggregated": aggregated
        }
    # For ModelOutput objects (like transformers), treat as dict
    elif hasattr(out_eager, "__dict__") and hasattr(out_compiled, "__dict__"):
        return compare_outputs(out_eager.__dict__, out_compiled.__dict__, tolerance_abs, tolerance_cos, use_larger_multiplier)
    else:
        # Fallback: try equality
        if out_eager == out_compiled:
            return {"status": "PASS", "note": "equal_non_tensor"}
        else:
            return {"status": "FAIL", "reason": "non_tensor_mismatch", "eager": str(out_eager)[:100], "compiled": str(out_compiled)[:100]}

def run_torchbench_model(model_name, mode="inference", dtype="fp32", inductor_backend="triton"):
    """Run a single torchbench model with precision comparison and benchmarking."""
    # Create a temporary file to store eager results for crash recovery
    eager_result_file_path = f"/tmp/eager_result_{model_name}_{os.getpid()}.json"

    try:
        import importlib
        sys.path.insert(0, "/home/huawei/h00925030/benchmark")

        candidates = [
            f"torchbenchmark.models.{model_name}",
            f"torchbenchmark.canary_models.{model_name}",
            f"torchbenchmark.models.fb.{model_name}",
        ]
        for c in candidates:
            try:
                module = importlib.import_module(c)
                break
            except ModuleNotFoundError:
                continue
        else:
            return {"status": "LOAD_FAIL", "details": f"Could not import {model_name}", "precision": None, "performance": None}

        benchmark_cls = getattr(module, "Model", None)
        if benchmark_cls is None:
            return {"status": "LOAD_FAIL", "details": f"{model_name}.Model is None", "precision": None, "performance": None}

        test_mode = "train" if mode == "training" else "eval"
        benchmark = benchmark_cls(test=test_mode, device="cpu", batch_size=None)
        model, example_inputs = benchmark.get_module()

        # Move model and inputs to NPU
        model = model.to("npu")
        example_inputs = move_to_device(example_inputs, "npu")
        # print("target_dtype = DTYPE_MAP.get(dtype, torch.float32)")

        # Convert to specified dtype
        target_dtype = DTYPE_MAP.get(dtype, torch.float32)
        model = model.to(target_dtype)
        # model = convert_model_dtype(model, target_dtype)
        # for name, param in model.named_parameters():
        #     if param.dtype != torch.bfloat16:
        #         print(f"Parameter {name} has dtype {param.dtype}")
        # for name, buf in model.named_buffers():
        #     if buf.dtype != torch.bfloat16:
        #         print(f"Buffer {name} has dtype {buf.dtype}")
        # if dtype != "fp32":
        example_inputs = convert_dtype(example_inputs, target_dtype)
        # print(example_inputs)

        torch.npu.synchronize()

        if mode == "training":
            model.train()
        else:
            model.eval()

        # Create independent copies of inputs for eager and inductor runs to prevent inplace modification issues
        eager_inputs = copy_inputs(example_inputs)
        inductor_inputs = copy_inputs(example_inputs)

        # Benchmark eager mode
        eager_results, out_eager = benchmark_forward(model, eager_inputs, mode="eager", dtype=target_dtype, inductor_backend=inductor_backend)
        out_eager_cpu = move_to_device(out_eager, "cpu")

        # Save eager results to temporary file for crash recovery
        eager_perf_data = {
            "first_run_ms": eager_results["first_run_time"],
            "avg_time_ms": eager_results["avg_time"],
            "min_time_ms": eager_results["min_time"],
            "max_time_ms": eager_results["max_time"],
            "throughput": eager_results["throughput"],
        }
        with open(eager_result_file_path, 'w') as f:
            json.dump({"eager": eager_perf_data}, f)
            f.flush()
            os.fsync(f.fileno())

        # Reset model for compiled benchmark
        # model = convert_model_dtype(model, target_dtype)
        model.eval()

        # Benchmark compiled mode
        compiled_success = False
        compilation_error = ""
        out_compiled_cpu = None
        compiled_results = None

        try:
            compiled_results, out_compiled = benchmark_forward(model, inductor_inputs, mode="inductor", dtype=target_dtype, inductor_backend=inductor_backend)
            torch.npu.synchronize()
            compiled_success = True
        except Exception as e:
            compilation_error = str(e)

        if not compiled_success:
            logger.error(f"Compilation error: {compilation_error}")
            return {
                "status": "NPU_BACKEND_FAIL",
                "details": "",
                "precision": None,
                "performance": {"eager": {
                "first_run_ms": eager_results["first_run_time"],
                "avg_time_ms": eager_results["avg_time"],
                "min_time_ms": eager_results["min_time"],
                "max_time_ms": eager_results["max_time"],
                "throughput": eager_results["throughput"],
            }, "inductor": None, "error": compilation_error}
            }

        out_compiled_cpu = move_to_device(out_compiled, "cpu")

        # Get model-specific tolerance
        tolerance_abs, tolerance_cos, use_larger_multiplier = get_tolerance(
            "torchbench", model_name, dtype, is_training=(mode == "training")
        )

        # Compare precision
        precision_result = compare_outputs(
            out_eager_cpu, out_compiled_cpu,
            tolerance_abs=tolerance_abs,
            tolerance_cos=tolerance_cos,
            use_larger_multiplier=use_larger_multiplier
        )
        if "children" in precision_result:
            # Complex output with children - include aggregated metrics
            precision_summary = {
                "status": precision_result["status"],
                "complex_output": True,
                "output_type": precision_result.get("output_type", "unknown"),
                "aggregated": precision_result.get("aggregated", {}),
                "children": precision_result["children"]
            }
        else:
            precision_summary = precision_result

        # Build performance summary
        performance_summary = {
            "dtype": dtype,
            "eager": {
                "first_run_ms": eager_results["first_run_time"],
                "avg_time_ms": eager_results["avg_time"],
                "min_time_ms": eager_results["min_time"],
                "max_time_ms": eager_results["max_time"],
                "throughput": eager_results["throughput"],
            },
            "inductor": {
                "compile_time": compiled_results["compile_time"],  # String from torch._dynamo.utils.compile_times()
                "first_run_ms": compiled_results["first_run_time"],
                "avg_time_ms": compiled_results["avg_time"],
                "min_time_ms": compiled_results["min_time"],
                "max_time_ms": compiled_results["max_time"],
                "throughput": compiled_results["throughput"],
            },
            "speedup": eager_results["avg_time"] / compiled_results["avg_time"] if compiled_results["avg_time"] > 0 else 0.0,
        }

        return {
            "status": "PASS",
            "details": "",
            "precision": precision_summary,
            "performance": performance_summary
        }

    except Exception as e:
        error_msg = str(e)
        logger.error(f"Runtime error: {error_msg}\nTraceback:\n{traceback.format_exc()}")
        # Try to load eager performance data from temporary file
        eager_perf = None
        if os.path.exists(eager_result_file_path):
            try:
                with open(eager_result_file_path, 'r') as f:
                    eager_data = json.load(f)
                    eager_perf = eager_data.get("eager")
            except:
                pass

        if eager_perf:
            return {
                "status": "NPU_BACKEND_FAIL",
                "details": "",
                "precision": None,
                "performance": {"eager": eager_perf, "inductor": None, "error": error_msg}
            }

        if "507035" in error_msg or "507057" in error_msg:
            return {"status": "NPU_BACKEND_FAIL", "details": "", "precision": None, "performance": None}
        elif "NPU out of memory" in error_msg:
            return {"status": "NPU_BACKEND_FAIL", "details": "", "precision": None, "performance": None}
        elif "Dynamo" in error_msg or "compile" in error_msg.lower():
            return {"status": "NPU_BACKEND_FAIL", "details": "", "precision": None, "performance": None}
        return {"status": "EAGER_FAIL", "details": "", "precision": None, "performance": None}

    finally:
        # Cleanup temporary file
        if os.path.exists(eager_result_file_path):
            try:
                os.remove(eager_result_file_path)
            except:
                pass

def run_huggingface_model(model_name, mode="inference", dtype="fp32", inductor_backend="triton"):
    """Run a single HuggingFace model with precision comparison and benchmarking."""
    # Create a temporary file to store eager results for crash recovery
    eager_result_file_path = f"/tmp/eager_result_{model_name}_{os.getpid()}.json"

    try:
        from transformers import (
            AlbertConfig, AlbertForMaskedLM,
            BertConfig, BertForMaskedLM,
            DistilBertConfig, DistilBertForMaskedLM,
            CamembertConfig, CamembertForMaskedLM,
            RobertaConfig, RobertaForMaskedLM,
            BartConfig, BartForCausalLM, BartForConditionalGeneration,
            GPT2Config, GPT2LMHeadModel,
            GPTJConfig, GPTJForCausalLM,
            T5Config, T5ForConditionalGeneration,
            ElectraConfig, ElectraForCausalLM,
            LongformerConfig, LongformerForMaskedLM,
            DebertaConfig, DebertaForMaskedLM,
            DebertaV2Config, DebertaV2ForMaskedLM,
            MBartConfig, MBartForConditionalGeneration, MBartForCausalLM,
            PegasusConfig, PegasusForConditionalGeneration, PegasusForCausalLM,
            XLNetConfig, XLNetLMHeadModel,
            FNetConfig, FNetForMaskedLM,
            ConvBertConfig, ConvBertForMaskedLM,
            LayoutLMConfig, LayoutLMForMaskedLM,
            M2M100Config, M2M100ForConditionalGeneration,
            PLBartConfig, PLBartForConditionalGeneration, PLBartForCausalLM,
            GPTNeoConfig, GPTNeoForCausalLM,
            OPTConfig, OPTForCausalLM,
            XGLMConfig, XGLMForCausalLM,
            Speech2Text2Config, Speech2Text2ForCausalLM,
            TrOCRConfig, TrOCRForCausalLM,
            MobileBertConfig, MobileBertForMaskedLM,
            BlenderbotConfig, BlenderbotForCausalLM, BlenderbotForConditionalGeneration,
            BlenderbotSmallConfig, BlenderbotSmallForCausalLM, BlenderbotSmallForConditionalGeneration,
        )

        decoder_models = {
            "BartForConditionalGeneration", "MBartForConditionalGeneration",
            "MT5ForConditionalGeneration", "T5ForConditionalGeneration", "T5Small",
            "PLBartForConditionalGeneration", "PegasusForConditionalGeneration",
            "M2M100ForConditionalGeneration",
            "BlenderbotForConditionalGeneration", "BlenderbotSmallForConditionalGeneration",
        }

        model_cls_map = {
            "AlbertForMaskedLM": (AlbertForMaskedLM, AlbertConfig),
            "BartForCausalLM": (BartForCausalLM, BartConfig),
            "BartForConditionalGeneration": (BartForConditionalGeneration, BartConfig),
            "BertForMaskedLM": (BertForMaskedLM, BertConfig),
            "BlenderbotForCausalLM": (BlenderbotForCausalLM, BlenderbotConfig),
            "BlenderbotForConditionalGeneration": (BlenderbotForConditionalGeneration, BlenderbotConfig),
            "BlenderbotSmallForCausalLM": (BlenderbotSmallForCausalLM, BlenderbotSmallConfig),
            "BlenderbotSmallForConditionalGeneration": (BlenderbotSmallForConditionalGeneration, BlenderbotSmallConfig),
            "CamemBert": (CamembertForMaskedLM, CamembertConfig),
            "DebertaForMaskedLM": (DebertaForMaskedLM, DebertaConfig),
            "DebertaV2ForMaskedLM": (DebertaV2ForMaskedLM, DebertaV2Config),
            "DistilBertForMaskedLM": (DistilBertForMaskedLM, DistilBertConfig),
            "DistillGPT2": (GPT2LMHeadModel, GPT2Config),
            "ElectraForCausalLM": (ElectraForCausalLM, ElectraConfig),
            "GPTJForCausalLM": (GPTJForCausalLM, GPTJConfig),
            "GPTNeoForCausalLM": (GPTNeoForCausalLM, GPTNeoConfig),
            "GoogleFnet": (FNetForMaskedLM, FNetConfig),
            "LayoutLMForMaskedLM": (LayoutLMForMaskedLM, LayoutLMConfig),
            "M2M100ForConditionalGeneration": (M2M100ForConditionalGeneration, M2M100Config),
            "MBartForCausalLM": (MBartForCausalLM, MBartConfig),
            "MBartForConditionalGeneration": (MBartForConditionalGeneration, MBartConfig),
            "MT5ForConditionalGeneration": (T5ForConditionalGeneration, T5Config),
            "MegatronBertForCausalLM": (BertForMaskedLM, BertConfig),
            "MobileBertForMaskedLM": (MobileBertForMaskedLM, MobileBertConfig),
            "OPTForCausalLM": (OPTForCausalLM, OPTConfig),
            "PLBartForCausalLM": (PLBartForCausalLM, PLBartConfig),
            "PLBartForConditionalGeneration": (PLBartForConditionalGeneration, PLBartConfig),
            "PegasusForCausalLM": (PegasusForCausalLM, PegasusConfig),
            "PegasusForConditionalGeneration": (PegasusForConditionalGeneration, PegasusConfig),
            "Speech2Text2ForCausalLM": (Speech2Text2ForCausalLM, Speech2Text2Config),
            "T5ForConditionalGeneration": (T5ForConditionalGeneration, T5Config),
            "T5Small": (T5ForConditionalGeneration, T5Config),
            "TrOCRForCausalLM": (TrOCRForCausalLM, TrOCRConfig),
            "XGLMForCausalLM": (XGLMForCausalLM, XGLMConfig),
            "XLNetLMHeadModel": (XLNetLMHeadModel, XLNetConfig),
            "YituTechConvBert": (ConvBertForMaskedLM, ConvBertConfig),
        }

        model_cls, config_cls = model_cls_map.get(model_name, (None, None))
        if model_cls is None or config_cls is None:
            return {"status": "LOAD_FAIL", "details": f"Model class not found for {model_name}", "precision": None, "performance": None}

        config = config_cls()
        model = model_cls(config)

        # Convert model to specified dtype before moving to NPU
        target_dtype = DTYPE_MAP.get(dtype, torch.float32)
        model = convert_model_dtype(model, target_dtype)
        model = model.to("npu")
        torch.npu.synchronize()

        batch_size = 1
        seq_length = 32
        vocab_size = getattr(config, "vocab_size", 30522)
        input_ids = torch.randint(0, vocab_size, (batch_size, seq_length), device="npu", dtype=torch.long)

        model.eval()
        is_decoder = model_name in decoder_models

        # Prepare inputs for benchmarking
        if is_decoder:
            decoder_input_ids = torch.randint(0, vocab_size, (batch_size, seq_length // 2), device="npu", dtype=torch.long)
            inputs = {"input_ids": input_ids, "decoder_input_ids": decoder_input_ids}
        else:
            inputs = input_ids

        # Create independent copies of inputs for eager and inductor runs to prevent inplace modification issues
        eager_inputs = copy_inputs(inputs)
        inductor_inputs = copy_inputs(inputs)

        # Benchmark eager mode
        eager_results, out_eager = benchmark_forward(model, eager_inputs, mode="eager", inductor_backend=inductor_backend)
        out_eager_cpu = move_to_device(out_eager, "cpu")

        # Save eager results to temporary file for crash recovery
        eager_perf_data = {
            "first_run_ms": eager_results["first_run_time"],
            "avg_time_ms": eager_results["avg_time"],
            "min_time_ms": eager_results["min_time"],
            "max_time_ms": eager_results["max_time"],
            "throughput": eager_results["throughput"],
        }
        with open(eager_result_file_path, 'w') as f:
            json.dump({"eager": eager_perf_data}, f)
            f.flush()
            os.fsync(f.fileno())

        # Reset model for compiled benchmark
        model = convert_model_dtype(model, target_dtype)
        model.eval()

        # Benchmark compiled mode
        compiled_success = False
        compilation_error = ""
        out_compiled_cpu = None
        compiled_results = None

        try:
            compiled_results, out_compiled = benchmark_forward(model, inductor_inputs, mode="inductor", inductor_backend=inductor_backend)
            torch.npu.synchronize()
            compiled_success = True
        except Exception as e:
            compilation_error = str(e)  # Store full error message

        if not compiled_success:
            return {
                "status": "NPU_BACKEND_FAIL",
                "details": f"Compilation error: {compilation_error}",
                "precision": None,
                "performance": {"eager": eager_results, "inductor": None, "error": compilation_error}
            }

        out_compiled_cpu = move_to_device(out_compiled, "cpu")

        # Get model-specific tolerance (huggingface suite)
        tolerance_abs, tolerance_cos, use_larger_multiplier = get_tolerance(
            "huggingface", model_name, dtype, is_training=(mode == "training")
        )

        # Compare precision
        precision_result = compare_outputs(
            out_eager_cpu, out_compiled_cpu,
            tolerance_abs=tolerance_abs,
            tolerance_cos=tolerance_cos,
            use_larger_multiplier=use_larger_multiplier
        )
        if "children" in precision_result:
            # Complex output with children - include aggregated metrics
            precision_summary = {
                "status": precision_result["status"],
                "complex_output": True,
                "output_type": precision_result.get("output_type", "unknown"),
                "aggregated": precision_result.get("aggregated", {}),
                "children": precision_result["children"]
            }
        else:
            precision_summary = precision_result

        # Build performance summary
        performance_summary = {
            "dtype": dtype,
            "eager": {
                "first_run_ms": eager_results["first_run_time"],
                "avg_time_ms": eager_results["avg_time"],
                "min_time_ms": eager_results["min_time"],
                "max_time_ms": eager_results["max_time"],
                "throughput": eager_results["throughput"],
            },
            "inductor": {
                "compile_time": compiled_results["compile_time"],  # String from torch._dynamo.utils.compile_times()
                "first_run_ms": compiled_results["first_run_time"],
                "avg_time_ms": compiled_results["avg_time"],
                "min_time_ms": compiled_results["min_time"],
                "max_time_ms": compiled_results["max_time"],
                "throughput": compiled_results["throughput"],
            },
            "speedup": eager_results["avg_time"] / compiled_results["avg_time"] if compiled_results["avg_time"] > 0 else 0.0,
        }

        return {
            "status": "PASS",
            "details": "",
            "precision": precision_summary,
            "performance": performance_summary
        }

    except Exception as e:
        error_msg = str(e)
        logger.error(f"Runtime error: {error_msg}\nTraceback:\n{traceback.format_exc()}")
        # Try to load eager performance data from temporary file
        eager_perf = None
        if os.path.exists(eager_result_file_path):
            try:
                with open(eager_result_file_path, 'r') as f:
                    eager_data = json.load(f)
                    eager_perf = eager_data.get("eager")
            except:
                pass

        if eager_perf:
            return {
                "status": "NPU_BACKEND_FAIL",
                "details": "",
                "precision": None,
                "performance": {"eager": eager_perf, "inductor": None, "error": error_msg}
            }

        if "507035" in error_msg or "507057" in error_msg:
            return {"status": "NPU_BACKEND_FAIL", "details": "", "precision": None, "performance": None}
        elif "NPU out of memory" in error_msg:
            return {"status": "NPU_BACKEND_FAIL", "details": "", "precision": None, "performance": None}
        elif "Dynamo" in error_msg or "compile" in error_msg.lower():
            return {"status": "NPU_BACKEND_FAIL", "details": "", "precision": None, "performance": None}
        return {"status": "EAGER_FAIL", "details": "", "precision": None, "performance": None}

    finally:
        # Cleanup temporary file
        if os.path.exists(eager_result_file_path):
            try:
                os.remove(eager_result_file_path)
            except:
                pass

def run_timm_model(model_name, mode="inference", dtype="fp32", inductor_backend="triton"):
    """Run a single TIMM model with precision comparison and benchmarking."""
    # Create a temporary file to store eager results for crash recovery
    # Use a predictable path that can be read by test.py after crash
    eager_result_file_path = f"/tmp/eager_result_{model_name}_{os.getpid()}.json"

    try:
        from timm.models import create_model
        from timm.data import resolve_data_config

        model = create_model(model_name, pretrained=False, num_classes=1000, in_chans=3)

        # Convert model to specified dtype before moving to NPU
        target_dtype = DTYPE_MAP.get(dtype, torch.float32)
        # model = convert_model_dtype(model, target_dtype)
        model = model.to(target_dtype)
        model = model.to("npu")
        torch.npu.synchronize()

        data_config = resolve_data_config({"model": model_name}, model=model, use_test_size=mode != "training")
        input_size = data_config["input_size"]
        # input_size is (C, H, W) - 3 elements, not 4
        # Create input with shape (batch_size, C, H, W)
        batch_size = 1
        input_tensor = torch.randn(batch_size, *input_size, device="npu", dtype=target_dtype)
        # print(input_tensor.shape)

        model.eval()

        # Create independent copies of inputs for eager and inductor runs to prevent inplace modification issues
        eager_input = copy_inputs(input_tensor)
        inductor_input = copy_inputs(input_tensor)

        # Benchmark eager mode
        eager_results, out_eager = timm_forward(model, eager_input, mode="eager", inductor_backend=inductor_backend)
        out_eager_cpu = move_to_device(out_eager, "cpu")

        # Save eager results to temporary file for crash recovery
        eager_perf_data = {
            "first_run_ms": eager_results["first_run_time"],
            "avg_time_ms": eager_results["avg_time"],
            "min_time_ms": eager_results["min_time"],
            "max_time_ms": eager_results["max_time"],
            "throughput": eager_results["throughput"],
        }
        with open(eager_result_file_path, 'w') as f:
            json.dump({"eager": eager_perf_data}, f)
            f.flush()
            os.fsync(f.fileno())

        # Reset model for compiled benchmark
        # model = convert_model_dtype(model, target_dtype)
        model.eval()

        # Benchmark compiled mode
        compiled_success = False
        compilation_error = ""
        out_compiled_cpu = None
        compiled_results = None

        try:
            compiled_results, out_compiled = timm_forward(model, inductor_input, mode="inductor", inductor_backend=inductor_backend)
            torch.npu.synchronize()
            compiled_success = True
        except Exception as e:
            compilation_error = str(e)

        if not compiled_success:
            logger.error(f"Compilation error: {compilation_error}")
            return {
                "status": "NPU_BACKEND_FAIL",
                "details": "",
                "precision": None,
                "performance": {"eager": {
                "first_run_ms": eager_results["first_run_time"],
                "avg_time_ms": eager_results["avg_time"],
                "min_time_ms": eager_results["min_time"],
                "max_time_ms": eager_results["max_time"],
                "throughput": eager_results["throughput"],
            }, "inductor": None, "error": compilation_error}
            }

        out_compiled_cpu = move_to_device(out_compiled, "cpu")

        # Get model-specific tolerance (timm suite)
        tolerance_abs, tolerance_cos, use_larger_multiplier = get_tolerance(
            "timm", model_name, dtype, is_training=(mode == "training")
        )

        # Compare precision
        precision_result = compare_outputs(
            out_eager_cpu, out_compiled_cpu,
            tolerance_abs=tolerance_abs,
            tolerance_cos=tolerance_cos,
            use_larger_multiplier=use_larger_multiplier
        )
        if "children" in precision_result:
            # Complex output with children - include aggregated metrics
            precision_summary = {
                "status": precision_result["status"],
                "complex_output": True,
                "output_type": precision_result.get("output_type", "unknown"),
                "aggregated": precision_result.get("aggregated", {}),
                "children": precision_result["children"]
            }
        else:
            precision_summary = precision_result

        # Build performance summary
        performance_summary = {
            "dtype": dtype,
            "eager": {
                "first_run_ms": eager_results["first_run_time"] ,
                "avg_time_ms": eager_results["avg_time"],
                "min_time_ms": eager_results["min_time"],
                "max_time_ms": eager_results["max_time"],
                "throughput": eager_results["throughput"],
            },
            "inductor": {
                "compile_time": compiled_results["compile_time"],  # String from torch._dynamo.utils.compile_times()
                "first_run_ms": compiled_results["first_run_time"],
                "avg_time_ms": compiled_results["avg_time"],
                "min_time_ms": compiled_results["min_time"],
                "max_time_ms": compiled_results["max_time"],
                "throughput": compiled_results["throughput"],
            },
            "speedup": eager_results["avg_time"] / compiled_results["avg_time"] if compiled_results["avg_time"] > 0 else 0.0,
        }

        return {
            "status": "PASS",
            "details": "",
            "precision": precision_summary,
            "performance": performance_summary
        }

    except Exception as e:
        error_msg = str(e)
        logger.error(f"Runtime error: {error_msg}\nTraceback:\n{traceback.format_exc()}")
        # Try to load eager performance data from temporary file
        eager_perf = None
        if os.path.exists(eager_result_file_path):
            try:
                with open(eager_result_file_path, 'r') as f:
                    eager_data = json.load(f)
                    eager_perf = eager_data.get("eager")
            except:
                pass

        if eager_perf:
            return {
                "status": "NPU_BACKEND_FAIL",
                "details": "",
                "precision": None,
                "performance": {"eager": eager_perf, "inductor": None, "error": error_msg}
            }
        return {"status": "NPU_BACKEND_FAIL", "details": "", "precision": None, "performance": None}

    finally:
        # Cleanup temporary file
        if os.path.exists(eager_result_file_path):
            try:
                os.remove(eager_result_file_path)
            except:
                pass

if __name__ == "__main__":
    import warnings
    import logging
    from datetime import datetime
    warnings.filterwarnings("ignore")

    # Setup logging
    log_dir = "/home/huawei/h00925030/benchmark_scripts/error_logs"
    os.makedirs(log_dir, exist_ok=True)

    suite = sys.argv[1]
    model_name = sys.argv[2]
    mode = sys.argv[3] if len(sys.argv) > 3 else "inference"
    dtype = sys.argv[4] if len(sys.argv) > 4 else "fp32"
    inductor_backend = sys.argv[5] if len(sys.argv) > 5 else "triton"

    # Setup file logging for errors
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_filename = f"{suite}_{model_name}_{dtype}_{inductor_backend}_{timestamp}.log"
    log_path = os.path.join(log_dir, log_filename)

    logging.basicConfig(
        level=logging.ERROR,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.FileHandler(log_path),
            logging.StreamHandler(sys.stderr)
        ]
    )
    logger = logging.getLogger(__name__)

    # Validate dtype
    if dtype not in DTYPE_MAP:
        result = {"status": "OTHER", "details": "", "precision": None, "performance": None, "log_path": log_path}
        logger.error(f"Invalid dtype: {dtype}. Supported: {list(DTYPE_MAP.keys())}")
        print(json.dumps(result))
        sys.exit(1)

    try:
        if suite == "torchbench":
            result = run_torchbench_model(model_name, mode, dtype, inductor_backend)
        elif suite == "huggingface":
            result = run_huggingface_model(model_name, mode, dtype, inductor_backend)
        elif suite == "timm":
            result = run_timm_model(model_name, mode, dtype, inductor_backend)
        else:
            result = {"status": "OTHER", "details": "", "precision": None, "performance": None}
            logger.error(f"Unknown suite: {suite}")

        result["log_path"] = log_path
        print(json.dumps(result))
    except Exception as e:
        # Catch any uncaught exceptions (including NPU C++ exceptions) and output JSON
        error_msg = str(e)
        logger.error(f"Runtime error: {error_msg}\nTraceback:\n{traceback.format_exc()}")
        result = {
            "status": "NPU_BACKEND_FAIL",
            "details": "",
            "precision": None,
            "performance": None,
            "log_path": log_path
        }
        print(json.dumps(result))
