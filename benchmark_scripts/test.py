#!/usr/bin/env python3
"""
NPU Benchmark Runner - Isolated Process Mode
Each model runs in its own subprocess to avoid NPU hardware state corruption.
"""

import argparse
import csv
import json
import logging
import os
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger(__name__)

# Models to skip due to known limitations
SKIP_MODELS = {
    # # PyTorch Geometric models
    # "basic_gnn_edgecnn", "basic_gnn_gcn", "basic_gnn_gin", "basic_gnn_sage",
    # "gat", "gcn",
    # # Detectron2 models (require coco data)
    # "detectron2_fasterrcnn_r_101_c4", "detectron2_fasterrcnn_r_101_dc5",
    # "detectron2_fasterrcnn_r_101_fpn", "detectron2_fasterrcnn_r_50_c4",
    # "detectron2_fasterrcnn_r_50_dc5", "detectron2_fasterrcnn_r_50_fpn",
    # "detectron2_fcos_r_50_fpn", "detectron2_maskrcnn", "detectron2_maskrcnn_r_101_c4",
    # "detectron2_maskrcnn_r_101_fpn", "detectron2_maskrcnn_r_50_c4",
    # "detectron2_maskrcnn_r_50_fpn", "detectron2_retinanet_r_101_fpn",
    # "detectron2_retinanet_r_50_fpn",
    # # Facebook internal models
    # "Background_Matting", "DALLE2_pytorch", "LearningToPaint", "Super_SloMo",
    # # HuggingFace models requiring token/download
    # "codellama", "hf_BigBird", "hf_Bloom", "hf_Llama", "hf_Opt",
    # "stable_diffusion", "stable_diffusion_2", "stable_diffusion_2_img2img",
    # "stable_diffusion_img2img",
    # # Models requiring special data
    # "maml_omniglot", "torchaudio_dynamic_chunk_ctc", "torchaudio_dynamic_chunk_w2l",
    # "torchaudio_fixed_chunk_ctc", "torchaudio_fixed_chunk_w2l",
    # "torchaudio_streaming_w2l", "torchrec_dlrm", "torchrec_dlrm_ebf",
    # "torchrec_dlrm_torchtensor",
    # # Models requiring external libraries
    # "dlrm", "doctr_det_predictor", "doctr_reco_predictor", "drq", "fambench_dlrm",
    # "diffuser_instruct_pix2pix", "diffuser_stable_diffusion",
    # "diffuser_stable_diffusion_v2", "diffuser_stable_diffusion_v2_img2img",
    # "mct", "neuralhmm", "pyhpc", "pytorch_fc", "pytorch_optimizer",
    # "sam_fast", "speech_transformer", "vits", "wav2llama",
    # "fastNLP_Bert", "functorch_maml_omniglot", "fambench_xlmr",
    # "hf_distil_whisper", "hf_mixtral", "llava", "mistral_7b_instruct",
    # "moondream", "orca_2", "phi_1_5", "phi_2",
    # "lit_llama", "lit_llama_generate", "lit_llama_lora",
    # "llama_v2_13b", "llama_v2_70b", "llama_v2_7b", "llama_v2_7b_16h",
    # "llama_v31_8b",
    # "mobilenet_v2_quantized_qat", "moco", "modded_nanogpt",
    # "hf_MPT_7b_instruct", "hf_T5", "hf_T5_base", "hf_T5_generate", "hf_T5_large",
    # "hf_Whisper", "hf_Yi", "hf_clip",
    # "stable_diffusion_text_encoder", "stable_diffusion_unet", "stable_diffusion_xl",
    # "timm_efficientnet", "timm_nfnet", "timm_regnet", "timm_resnest",
    # "timm_vision_transformer", "timm_vision_transformer_large",
    # # CUDA-only models
    # "simple_gpt", "simple_gpt_tp_manual", "timm_efficientdet",
    # # Models requiring missing data
    # "pytorch_stargan", "vision_maskrcnn", "yolov3",
    # # Models with missing dependencies
    # "sam", "pytorch_CycleGAN_and_pix2pix", "sage", "soft_actor_critic",
    # "tacotron2", "torch_multimodal_clip",
    # # Models with quantization issues
    # "resnet50_quantized_qat",
    # # Models with other issues
    # "maml", "opacus_cifar10", "hf_Reformer",
    # # Models with NPU backend compilation issues (stride/view errors)
    # "BartForConditionalGeneration",
    # "crossvit_9_240", "deit_base_distilled_patch16_224",
    # "mobilevit_s", "pit_b_224", "vit_base_patch16_224",
    # "volo_d1_224", "twins_pcpvt_base",
    # # Models with timeout issues
    # "BartForCausalLM", "DistillGPT2", "OPTForCausalLM",
    # "hf_Bart", "hf_GPT2", "hf_GPT2_generate", "hf_GPT2_large",
    # "hf_Longformer", "nanogpt",
    # # Models with NPU backend issues
    # "hf_GPT2_generate", "pyhpc_isoneutral_mixing",
    # # Models with no model class (HuggingFace)
    # "AlbertForQuestionAnswering", "BertForQuestionAnswering",
    # "DebertaForQuestionAnswering", "DebertaV2ForQuestionAnswering",
    # "DistilBertForQuestionAnswering", "ElectraForQuestionAnswering",
    # "GPT2ForSequenceClassification", "GPTJForQuestionAnswering",
    # "GPTNeoForSequenceClassification", "LayoutLMForSequenceClassification",
    # "MegatronBertForQuestionAnswering", "MobileBertForQuestionAnswering",
    # "RobertaForCausalLM", "RobertaForQuestionAnswering",
    # # Models with encoder-decoder stride issues
    # "BlenderbotForConditionalGeneration", "BlenderbotSmallForConditionalGeneration",
    # "M2M100ForConditionalGeneration",
    # "MBartForConditionalGeneration", "PLBartForConditionalGeneration",
    # "PegasusForConditionalGeneration",
    # # Models with timeout issues
    # "AllenaiLongformerBase", "BlenderbotSmallForCausalLM",
    # "MBartForCausalLM", "PLBartForCausalLM", "PegasusForCausalLM",
    # # Models with eager execution issues
    # "BlenderbotForCausalLM", "Speech2Text2ForCausalLM",
}


def get_torchbench_models():
    """Get all torchbench model names from file."""
    models_file = "/home/huawei/h00925030/benchmark_scripts/torchbench_models.txt"
    if os.path.exists(models_file):
        with open(models_file) as f:
            models = [line.strip() for line in f if line.strip()]
        return [m for m in models if m not in SKIP_MODELS]
    return []


def get_huggingface_models():
    """Get all HuggingFace model names."""
    all_models = [
        "AlbertForMaskedLM", "AllenaiLongformerBase",
        "BertForMaskedLM", "CamemBert",
        "DebertaForMaskedLM", "DebertaV2ForMaskedLM",
        "DistilBertForMaskedLM",
        "ElectraForCausalLM", "GPTJForCausalLM", "GPTNeoForCausalLM",
        "GoogleFnet", "LayoutLMForMaskedLM", "MT5ForConditionalGeneration",
        "MegatronBertForCausalLM", "MobileBertForMaskedLM",
        "T5ForConditionalGeneration", "T5Small", "TrOCRForCausalLM",
        "XGLMForCausalLM", "XLNetLMHeadModel", "YituTechConvBert",
    ]
    return [m for m in all_models if m not in SKIP_MODELS]


def get_timm_models():
    """Get all TIMM model names from file."""
    models_file = "/home/huawei/h00925030/benchmark_scripts/timm_models.txt"
    if os.path.exists(models_file):
        with open(models_file) as f:
            models = [line.strip() for line in f if line.strip()]
        return [m for m in models if m not in SKIP_MODELS]
    return []


def run_model_in_subprocess(suite, model_name, mode, dtype="fp32", inductor_backend="triton", timeout=600, log_dir="/home/huawei/h00925030/benchmark_scripts/error_logs"):
    """Run a single model in a subprocess."""
    import glob
    from datetime import datetime
    try:
        eager_result_file = None

        # Check for existing eager result files from previous runs
        eager_pattern = f"/tmp/eager_result_{model_name}_*.json"
        existing_files = glob.glob(eager_pattern)
        if existing_files:
            eager_result_file = max(existing_files, key=os.path.getctime)

        result = subprocess.run(
            [sys.executable, "/home/huawei/h00925030/benchmark_scripts/run_single_model.py", suite, model_name, mode, dtype, inductor_backend],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,  # Capture stderr for full error details
            text=True,
        )
        # print(result.stdout)

        if result.returncode == 0:
            def extract_json_from_output(text):
                """Extract JSON from output that may contain MLIR IR code."""
                # Strategy: Find the last valid JSON object (our result is at the end)
                # MLIR IR contains braces but our JSON has specific keys

                # First, try to find JSON by looking for our expected keys
                import re
                # Look for JSON objects that contain "status" key
                json_pattern = r'\{[^{}]*"status"[^{}]*\}'
                matches = re.findall(json_pattern, text, re.DOTALL)
                for match in reversed(matches):
                    try:
                        data = json.loads(match)
                        if "status" in data:
                            return data
                    except json.JSONDecodeError:
                        continue

                # Fallback: Try to find nested JSON by counting braces
                brace_count = 0
                start = -1
                for i, ch in enumerate(text):
                    if ch == '{':
                        if brace_count == 0:
                            start = i
                        brace_count += 1
                    elif ch == '}':
                        brace_count -= 1
                        if brace_count == 0 and start != -1:
                            candidate = text[start:i+1]
                            try:
                                data = json.loads(candidate)
                                if "status" in data:
                                    return data
                            except json.JSONDecodeError:
                                pass
                return None

            data = extract_json_from_output(result.stdout)
            if data:
                log.info(f"output: {data}")
                status = data.get("status", "OTHER")
                log_path = data.get("log_path", "")
                details = ""  # Initialize details

                # Save error log for failed runs (even if returncode=0 but status indicates error)
                if status in ["NPU_BACKEND_FAIL", "ERROR", "FAIL"]:
                    if not log_path:
                        # Create error log if not provided by subprocess
                        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
                        log_filename = f"{suite}_{model_name}_{dtype}_{inductor_backend}_{timestamp}.log"
                        log_path = os.path.join(log_dir, log_filename)
                        os.makedirs(log_dir, exist_ok=True)

                        # Format stdout with proper structure for readability
                        import re
                        stdout_lines = result.stdout.split('\n') if result.stdout else []

                        # Separate warnings from JSON
                        warnings = [line for line in stdout_lines if line.startswith('[Warning]')]
                        non_warning_lines = [line for line in stdout_lines if not line.startswith('[Warning]')]
                        json_str = '\n'.join(non_warning_lines).strip()

                        # Try to format JSON
                        formatted_json = json_str
                        if json_str:
                            try:
                                # Try parsing the cleaned JSON
                                stdout_data = json.loads(json_str)
                                formatted_json = json.dumps(stdout_data, indent=2, ensure_ascii=False)
                            except json.JSONDecodeError:
                                # Try to extract JSON object by finding balanced braces
                                # Look for '{' followed by '"status"' and find matching '}'
                                start_idx = json_str.find('{')
                                if start_idx != -1:
                                    brace_count = 0
                                    end_idx = -1
                                    for i, ch in enumerate(json_str[start_idx:], start_idx):
                                        if ch == '{':
                                            brace_count += 1
                                        elif ch == '}':
                                            brace_count -= 1
                                            if brace_count == 0:
                                                end_idx = i + 1
                                                break
                                    if end_idx > start_idx:
                                        try:
                                            json_candidate = json_str[start_idx:end_idx]
                                            stdout_data = json.loads(json_candidate)
                                            formatted_json = json.dumps(stdout_data, indent=2, ensure_ascii=False)
                                        except json.JSONDecodeError:
                                            pass

                        # Build formatted output
                        stdout_formatted_parts = []
                        if warnings:
                            stdout_formatted_parts.append(f"=== Warnings ({len(warnings)} lines) ===")
                            stdout_formatted_parts.extend(warnings)
                            stdout_formatted_parts.append("")
                        stdout_formatted_parts.append("=== JSON Output ===")
                        stdout_formatted_parts.append(formatted_json)
                        stdout_formatted = '\n'.join(stdout_formatted_parts)

                        error_log_content = f"""Subprocess Error Log
====================
Timestamp: {datetime.now().isoformat()}
Command: {sys.executable} /home/huawei/h00925030/benchmark_scripts/run_single_model.py {suite} {model_name} {mode} {dtype} {inductor_backend}
Return Code: {result.returncode}
Status: {status}

=== STDOUT (formatted JSON) ===
{stdout_formatted}

=== STDERR (full output) ===
{result.stderr if result.stderr else 'N/A'}
"""

                        with open(log_path, 'w') as f:
                            f.write(error_log_content)
                        log.info(f"Error log saved to: {log_path}")

                    # Extract core error from log file
                    if log_path and os.path.exists(log_path):
                        try:
                            with open(log_path, 'r') as f:
                                log_content = f.read()
                            # Extract core error message from log
                            # Look for ERROR level messages
                            import re
                            error_pattern = r'\[ERROR\]\s*(.+?)(?:\n|$)'
                            error_matches = re.findall(error_pattern, log_content)
                            if error_matches:
                                # Take the first error message, truncate if too long
                                core_error = error_matches[0].strip()
                                if len(core_error) > 200:
                                    core_error = core_error[:200] + "..."
                                details = core_error
                        except Exception as e:
                            log.warning(f"Failed to read log file: {e}")

                return (
                    status,
                    data.get("details", "") or details,
                    data.get("precision", None),
                    data.get("performance", None),
                    log_path
                )

            return "OTHER", f"Could not parse JSON from output", None, None
        else:
            # Include stderr output for full error details
            stderr_output = result.stderr if result.stderr else ""

            # Check for eager result file from crash recovery (search after subprocess completes)
            eager_perf = None
            eager_result_file = None
            eager_pattern = f"/tmp/eager_result_{model_name}_*.json"
            existing_files = glob.glob(eager_pattern)
            if existing_files:
                eager_result_file = max(existing_files, key=os.path.getctime)
                if os.path.exists(eager_result_file):
                    try:
                        with open(eager_result_file, 'r') as f:
                            eager_data = json.load(f)
                            eager_perf = eager_data.get("eager")
                        # Clean up the temporary file
                        os.remove(eager_result_file)
                    except Exception as e:
                        log.warning(f"Failed to read eager result file: {e}")

            # Save error log
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_filename = f"{suite}_{model_name}_{dtype}_{inductor_backend}_{timestamp}.log"
            log_path = os.path.join(log_dir, log_filename)
            os.makedirs(log_dir, exist_ok=True)

            error_log_content = f"""Subprocess Error Log
====================
Timestamp: {datetime.now().isoformat()}
Command: {sys.executable} /home/huawei/h00925030/benchmark_scripts/run_single_model.py {suite} {model_name} {mode} {dtype} {inductor_backend}
Return Code: {result.returncode}

=== STDOUT (full output) ===
{result.stdout if result.stdout else 'N/A'}

=== STDERR (full output) ===
{stderr_output if stderr_output else 'N/A'}
"""

            with open(log_path, 'w') as f:
                f.write(error_log_content)
            log.info(f"Error log saved to: {log_path}")

            # Extract core error from log file
            details = ""
            try:
                with open(log_path, 'r') as f:
                    log_content = f.read()
                import re
                error_pattern = r'\[ERROR\]\s*(.+?)(?:\n|$)'
                error_matches = re.findall(error_pattern, log_content)
                if error_matches:
                    core_error = error_matches[0].strip()
                    if len(core_error) > 200:
                        core_error = core_error[:200] + "..."
                    details = core_error
            except Exception as e:
                log.warning(f"Failed to read log file: {e}")

            if eager_perf:
                return (
                    "NPU_BACKEND_FAIL",
                    details,
                    None,
                    {"eager": eager_perf, "inductor": None, "error": f"Process failed with code {result.returncode}"},
                    log_path
                )

            return "OTHER", details, None, None, log_path

    except subprocess.TimeoutExpired:
        return "OTHER", f"Timeout after {timeout} seconds", None, None, ""
    except Exception as e:
        return "OTHER", str(e), None, None, ""


def run_benchmark(suites=["torchbench", "huggingface", "timm"], mode="inference", dtype="fp32", output_csv=None, only_model=None, inductor_backend="triton"):
    """Run benchmarks for all specified suites."""
    results = []
    # Get timestamp once at the start for all saves
    from datetime import datetime
    date_str = datetime.now().strftime("%Y%m%d%H%M")

    model_getters = {
        "torchbench": get_torchbench_models,
        "huggingface": get_huggingface_models,
        "timm": get_timm_models,
    }

    for suite in suites:
        if suite not in model_getters:
            log.warning(f"Unknown suite: {suite}")
            continue

        model_names = model_getters[suite]()
        log.info(f"Running {suite} ({len(model_names)} models) - {mode} mode, {dtype}, backend: {inductor_backend}")

        for i, model_name in enumerate(model_names):
            if only_model and model_name != only_model:
                continue

            log.info(f"[{i+1}/{len(model_names)}] {suite}/{model_name} ({mode}, {dtype}, {inductor_backend})")

            status, details, precision, performance, log_path = run_model_in_subprocess(suite, model_name, mode, dtype, inductor_backend)
            if log_path:
                log.info(f"log_path: {log_path}")
            log.info(f"precision: {precision}")
            if performance:
                speedup = performance.get('speedup')
                if speedup is not None and isinstance(speedup, (int, float)):
                    log.info(f"speedup: {speedup:.2f}x")
                else:
                    log.info(f"speedup: N/A (inductor compilation failed)")

            # Extract precision status for logging
            precision_status = "N/A"
            if precision:
                prec_status = precision.get("status", "N/A")
                is_complex = precision.get("complex_output", False)

                if is_complex:
                    # Complex output with children - use aggregated metrics
                    aggregated = precision.get("aggregated", {})
                    agg_metrics = aggregated.get("aggregated_metrics", {})
                    overall_status = aggregated.get("overall_status", "N/A")
                    pass_count = aggregated.get("pass_count", 0)
                    fail_count = aggregated.get("fail_count", 0)
                    total_count = aggregated.get("total_count", 0)

                    if agg_metrics:
                        max_rel = agg_metrics.get("max_rel_error", "N/A")
                        mean_rel = agg_metrics.get("mean_rel_error", "N/A")
                        min_cos = agg_metrics.get("min_cosine_sim", "N/A")
                        precision_status = f"{prec_status} (children: {pass_count}/{total_count} pass, max_rel_err: {max_rel:.2e}, min_cos_sim: {min_cos:.6f})"
                    else:
                        precision_status = f"{prec_status} (children: {pass_count}/{total_count} pass)"
                else:
                    # Simple output - use direct metrics
                    metrics = precision.get("metrics", {})
                    if metrics:
                        max_rel = metrics.get("max_rel_error", "N/A")
                        mean_rel = metrics.get("mean_rel_error", "N/A")
                        cos_sim = metrics.get("cosine_sim", "N/A")
                        precision_status = f"{prec_status} (max_rel_err: {max_rel:.2e}, mean_rel_err: {mean_rel:.2e}, cos_sim: {cos_sim:.6f})"
                    else:
                        precision_status = prec_status

            result = {
                "model": model_name,
                "suite": suite,
                "mode": mode,
                "dtype": dtype,
                "status": status,
                "details": details,
                "precision": precision,
                "performance": performance,
                "log_path": log_path,
            }
            results.append(result)

            log.info(f"  {status}: {details if details else ''}")
            if precision_status != "N/A":
                log.info(f"    precision: {precision_status}")

            if output_csv:
                save_results(results, output_csv, suites=[suite], mode=mode, dtype=dtype, inductor_backend=inductor_backend, date_str=date_str)

    return results


def save_results(results, output_csv, suites=None, mode=None, dtype=None, inductor_backend=None, date_str=None):
    """Save results to CSV with performance metrics."""
    if not results:
        return

    # Generate timestamp if not provided
    if date_str is None:
        from datetime import datetime
        date_str = datetime.now().strftime("%Y%m%d%H%M")

    output_dir = os.path.dirname(output_csv)
    output_filename = os.path.basename(output_csv)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)

    # Build filename with config: name_suites_dtype_backend_date.ext
    name, ext = os.path.splitext(output_filename)
    config_parts = []
    if suites:
        config_parts.append("_".join(suites))
    if dtype:
        config_parts.append(dtype)
    if inductor_backend:
        config_parts.append(inductor_backend)
    if mode:
        config_parts.append(mode)
    config_str = "_".join(config_parts) if config_parts else ""
    dated_filename = f"{name}{config_str}_{date_str}{ext}"
    dated_output_csv = os.path.join(output_dir if output_dir else ".", dated_filename)

    # Flatten performance data for CSV
    fieldnames = [
        "model", "suite", "mode", "dtype", "status", "details", "log_path",
        # Precision metrics (complex output support)
        "precision_status", "complex_output", "output_type",
        "children_pass_count", "children_fail_count", "children_total_count",
        "max_abs_diff", "mean_abs_diff",
        "max_rel_error", "mean_rel_error", "std_rel_error", "cosine_sim",
        "tolerance_abs", "effective_tolerance", "use_larger_multiplier",
        # Performance metrics
        "eager_avg_time_ms", "eager_throughput",
        "inductor_compile_time", "inductor_avg_time_ms", "inductor_throughput",
        "speedup"
    ]
    with open(dated_output_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            row = {
                "model": r["model"],
                "suite": r["suite"],
                "mode": r["mode"],
                "dtype": r.get("dtype", "fp32"),
                "status": r["status"],
                "details": r["details"] if r["details"] else "",
                "log_path": r.get("log_path", ""),
                # Precision metrics (complex output support)
                "precision_status": None,
                "complex_output": False,
                "output_type": None,
                "children_pass_count": None,
                "children_fail_count": None,
                "children_total_count": None,
                "max_abs_diff": None,
                "mean_abs_diff": None,
                "max_rel_error": None,
                "mean_rel_error": None,
                "std_rel_error": None,
                "cosine_sim": None,
                "tolerance_abs": None,
                "effective_tolerance": None,
                "use_larger_multiplier": None,
                # Performance metrics
                "eager_avg_time_ms": None,
                "eager_throughput": None,
                "inductor_compile_time": None,
                "inductor_avg_time_ms": None,
                "inductor_throughput": None,
                "speedup": None,
            }

            # Extract precision data
            if r.get("precision"):
                prec = r["precision"]
                row["precision_status"] = prec.get("status")
                is_complex = prec.get("complex_output", False)
                row["complex_output"] = is_complex

                if is_complex:
                    # Complex output - use aggregated metrics
                    row["output_type"] = prec.get("output_type", "unknown")
                    aggregated = prec.get("aggregated", {})
                    row["children_pass_count"] = aggregated.get("pass_count")
                    row["children_fail_count"] = aggregated.get("fail_count")
                    row["children_total_count"] = aggregated.get("total_count")

                    # Use aggregated metrics
                    agg_metrics = aggregated.get("aggregated_metrics", {})
                    if agg_metrics:
                        row["max_abs_diff"] = agg_metrics.get("max_abs_diff")
                        row["mean_abs_diff"] = agg_metrics.get("mean_abs_diff")
                        row["max_rel_error"] = agg_metrics.get("max_rel_error")
                        row["mean_rel_error"] = agg_metrics.get("mean_rel_error")
                        row["cosine_sim"] = agg_metrics.get("min_cosine_sim")  # Use min for worst case
                else:
                    # Simple output - use direct metrics
                    metrics = prec.get("metrics", {})
                    if metrics:
                        row["max_abs_diff"] = metrics.get("max_abs_diff")
                        row["mean_abs_diff"] = metrics.get("mean_abs_diff")
                        row["max_rel_error"] = metrics.get("max_rel_error")
                        row["mean_rel_error"] = metrics.get("mean_rel_error")
                        row["std_rel_error"] = metrics.get("std_rel_error")
                        row["cosine_sim"] = metrics.get("cosine_sim")

                # Extract tolerance info (only for simple outputs)
                if not is_complex:
                    tol_info = prec.get("tolerance", {})
                    if tol_info:
                        row["tolerance_abs"] = tol_info.get("abs_tolerance")
                        row["effective_tolerance"] = tol_info.get("effective_tolerance")
                        row["use_larger_multiplier"] = tol_info.get("use_larger_multiplier")

            # Extract performance data
            if r.get("performance"):
                perf = r["performance"]
                if perf.get("eager"):
                    row["eager_avg_time_ms"] = perf["eager"].get("avg_time_ms")
                    row["eager_throughput"] = perf["eager"].get("throughput")
                if perf.get("inductor"):
                    row["inductor_compile_time"] = perf["inductor"].get("compile_time")
                    row["inductor_avg_time_ms"] = perf["inductor"].get("avg_time_ms")
                    row["inductor_throughput"] = perf["inductor"].get("throughput")
                row["speedup"] = perf.get("speedup")

            writer.writerow(row)

    log.info(f"Saved {len(results)} results to {dated_output_csv}")


def print_summary(results):
    """Print summary of results."""
    total = len(results)
    by_status = defaultdict(int)
    by_suite = defaultdict(lambda: defaultdict(int))
    by_dtype = defaultdict(lambda: defaultdict(int))

    # Track precision metrics
    precision_pass = 0
    precision_fail = 0
    precision_complex = 0
    precision_stats = {"max_rel_errors": [], "cosine_sims": []}
    children_stats = {"total_children": 0, "pass_children": 0, "fail_children": 0}

    for r in results:
        by_status[r["status"]] += 1
        by_suite[r["suite"]][r["status"]] += 1
        by_dtype[r.get("dtype", "fp32")][r["status"]] += 1

        # Collect precision metrics
        if r.get("precision"):
            prec = r["precision"]
            prec_status = prec.get("status")
            is_complex = prec.get("complex_output", False)

            if prec_status == "PASS":
                precision_pass += 1
            elif prec_status == "FAIL":
                precision_fail += 1

            if is_complex:
                precision_complex += 1
                # Use aggregated metrics for complex outputs
                aggregated = prec.get("aggregated", {})
                children_stats["total_children"] += aggregated.get("total_count", 0)
                children_stats["pass_children"] += aggregated.get("pass_count", 0)
                children_stats["fail_children"] += aggregated.get("fail_count", 0)

                agg_metrics = aggregated.get("aggregated_metrics", {})
                if agg_metrics:
                    if agg_metrics.get("max_rel_error") is not None:
                        precision_stats["max_rel_errors"].append(agg_metrics["max_rel_error"])
                    if agg_metrics.get("min_cosine_sim") is not None:
                        precision_stats["cosine_sims"].append(agg_metrics["min_cosine_sim"])
            else:
                # Simple output - use direct metrics
                metrics = prec.get("metrics", {})
                if metrics:
                    if metrics.get("max_rel_error") is not None:
                        precision_stats["max_rel_errors"].append(metrics["max_rel_error"])
                    if metrics.get("cosine_sim") is not None:
                        precision_stats["cosine_sims"].append(metrics["cosine_sim"])

    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)
    print(f"Total models tested: {total}")
    print(f"\nBy Status:")
    for status, count in sorted(by_status.items()):
        pct = count / total * 100
        print(f"  {status}: {count} ({pct:.1f}%)")

    print("\nBy Suite:")
    for suite, statuses in sorted(by_suite.items()):
        suite_total = sum(statuses.values())
        print(f"\n  {suite} ({suite_total} models):")
        for status, count in sorted(statuses.items()):
            pct = count / suite_total * 100
            print(f"    {status}: {count} ({pct:.1f}%)")

    print("\nBy Data Type:")
    for dtype, statuses in sorted(by_dtype.items()):
        dtype_total = sum(statuses.values())
        print(f"\n  {dtype} ({dtype_total} models):")
        for status, count in sorted(statuses.items()):
            pct = count / dtype_total * 100
            print(f"    {status}: {count} ({pct:.1f}%)")

    print("\n" + "-" * 60)
    print("PRECISION SUMMARY")
    print("-" * 60)
    print(f"Precision PASS: {precision_pass}")
    print(f"Precision FAIL: {precision_fail}")
    print(f"Complex outputs (with children): {precision_complex}")

    if precision_complex > 0:
        print(f"\nChildren Statistics:")
        print(f"  Total children: {children_stats['total_children']}")
        print(f"  Passed children: {children_stats['pass_children']}")
        print(f"  Failed children: {children_stats['fail_children']}")
        if children_stats['total_children'] > 0:
            pass_rate = children_stats['pass_children'] / children_stats['total_children'] * 100
            print(f"  Children pass rate: {pass_rate:.1f}%")

    if precision_stats["max_rel_errors"]:
        avg_rel_err = sum(precision_stats["max_rel_errors"]) / len(precision_stats["max_rel_errors"])
        max_rel_err = max(precision_stats["max_rel_errors"])
        print(f"\nRelative Error Metrics:")
        print(f"  Average max relative error: {avg_rel_err:.2e}")
        print(f"  Maximum relative error: {max_rel_err:.2e}")

    if precision_stats["cosine_sims"]:
        avg_cos_sim = sum(precision_stats["cosine_sims"]) / len(precision_stats["cosine_sims"])
        min_cos_sim = min(precision_stats["cosine_sims"])
        print(f"\nCosine Similarity Metrics:")
        print(f"  Average cosine similarity: {avg_cos_sim:.6f}")
        print(f"  Minimum cosine similarity: {min_cos_sim:.6f}")

    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NPU Benchmark Runner (Isolated Mode)")
    parser.add_argument("--suites", nargs="+", default=["torchbench", "huggingface", "timm"],
                        help="Benchmark suites to run")
    parser.add_argument("--mode", choices=["inference", "training"], default="inference",
                        help="Benchmark mode")
    parser.add_argument("--dtype", choices=["fp32", "fp16", "bf16"], default="fp32",
                        help="Data type for benchmarking")
    parser.add_argument("--output", default="/home/huawei/h00925030/benchmark_scripts/results/npu_benchmark_results.csv",
                        help="Output CSV file")
    parser.add_argument("--only", type=str, default=None,
                        help="Run only specific model")
    parser.add_argument("--inductor-backend", default="triton",
                        help="Inductor backend: triton, dvm, mlir")

    args = parser.parse_args()

    results = run_benchmark(
        suites=args.suites,
        mode=args.mode,
        dtype=args.dtype,
        output_csv=args.output,
        only_model=args.only,
        inductor_backend=args.inductor_backend
    )
    print_summary(results)
    save_results(results, args.output, suites=args.suites, mode=args.mode, dtype=args.dtype, inductor_backend=args.inductor_backend)
