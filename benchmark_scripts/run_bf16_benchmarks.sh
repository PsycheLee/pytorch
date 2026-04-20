#!/bin/bash
# Run BF16 benchmarks only with 3 backends (triton, dvm, mlir)
# Features: Logging and date-based output organization

cd /home/huawei/h00925030

# =============================================================================
# Date and Output Directory Configuration
# =============================================================================
DATE=$(date +%Y%m%d_%H%M%S)
OUTPUT_BASE="/home/huawei/h00925030/benchmark_results"
OUTPUT_DIR="${OUTPUT_BASE}/bf16_${DATE}"
LOG_FILE="${OUTPUT_DIR}/run_bf16_benchmarks.log"

# Create output directory
mkdir -p "${OUTPUT_DIR}"

echo "========================================="
echo "BF16 Benchmark Run Started: $(date)"
echo "Output Directory: ${OUTPUT_DIR}"
echo "Log File: ${LOG_FILE}"
echo "=========================================" | tee -a "${LOG_FILE}"

echo "=== Torchbench BF16 ===" | tee -a "${LOG_FILE}"
echo "Running triton..." | tee -a "${LOG_FILE}"
python benchmark_scripts/test.py --suites torchbench --dtype bf16 --inductor-backend triton --output "${OUTPUT_DIR}/npu_torchbench_bf16_triton.csv" 2>&1 | tee -a "${LOG_FILE}"
echo "Running dvm..." | tee -a "${LOG_FILE}"
python benchmark_scripts/test.py --suites torchbench --dtype bf16 --inductor-backend dvm --output "${OUTPUT_DIR}/npu_torchbench_bf16_dvm.csv" 2>&1 | tee -a "${LOG_FILE}"
echo "Running mlir..." | tee -a "${LOG_FILE}"
python benchmark_scripts/test.py --suites torchbench --dtype bf16 --inductor-backend mlir --output "${OUTPUT_DIR}/npu_torchbench_bf16_mlir.csv" 2>&1 | tee -a "${LOG_FILE}"

echo "" | tee -a "${LOG_FILE}"
echo "=== TIMM BF16 ===" | tee -a "${LOG_FILE}"
echo "Running triton..." | tee -a "${LOG_FILE}"
python benchmark_scripts/test.py --suites timm --dtype bf16 --inductor-backend triton --output "${OUTPUT_DIR}/npu_timm_bf16_triton.csv" 2>&1 | tee -a "${LOG_FILE}"
echo "Running dvm..." | tee -a "${LOG_FILE}"
python benchmark_scripts/test.py --suites timm --dtype bf16 --inductor-backend dvm --output "${OUTPUT_DIR}/npu_timm_bf16_dvm.csv" 2>&1 | tee -a "${LOG_FILE}"
echo "Running mlir..." | tee -a "${LOG_FILE}"
python benchmark_scripts/test.py --suites timm --dtype bf16 --inductor-backend mlir --output "${OUTPUT_DIR}/npu_timm_bf16_mlir.csv" 2>&1 | tee -a "${LOG_FILE}"

echo "" | tee -a "${LOG_FILE}"
echo "All BF16 benchmarks completed!" | tee -a "${LOG_FILE}"

echo "" | tee -a "${LOG_FILE}"
echo "=== Merging results to Excel ===" | tee -a "${LOG_FILE}"
python /home/huawei/h00925030/merge_results.py --output "${OUTPUT_DIR}/npu_benchmark_bf16_results.xlsx" --csv-files "${OUTPUT_DIR}/npu_torchbench_bf16_triton.csv" "${OUTPUT_DIR}/npu_torchbench_bf16_dvm.csv" "${OUTPUT_DIR}/npu_torchbench_bf16_mlir.csv" "${OUTPUT_DIR}/npu_timm_bf16_triton.csv" "${OUTPUT_DIR}/npu_timm_bf16_dvm.csv" "${OUTPUT_DIR}/npu_timm_bf16_mlir.csv" 2>&1 | tee -a "${LOG_FILE}"

echo "" | tee -a "${LOG_FILE}"
echo "========================================="
echo "BF16 Benchmark Run Completed: $(date)"
echo "Output Directory: ${OUTPUT_DIR}"
echo "Log File: ${LOG_FILE}"
echo "Final Excel: ${OUTPUT_DIR}/npu_benchmark_bf16_results.xlsx"
echo "=========================================" | tee -a "${LOG_FILE}"
