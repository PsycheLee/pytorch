#!/bin/bash
# Run all benchmarks with 3 backends (triton, dvm, mlir) and 2 dtypes (bf16, fp32)
# Features: Logging and date-based output organization

cd /home/huawei/h00925030

# =============================================================================
# Date and Output Directory Configuration
# =============================================================================
DATE=$(date +%Y%m%d_%H%M%S)
OUTPUT_BASE="/home/huawei/h00925030/benchmark_results"
OUTPUT_DIR="${OUTPUT_BASE}/${DATE}"
LOG_FILE="${OUTPUT_DIR}/run_all_benchmarks.log"

# Create output directory
mkdir -p "${OUTPUT_DIR}"

echo "========================================="
echo "Benchmark Run Started: $(date)"
echo "Output Directory: ${OUTPUT_DIR}"
echo "Log File: ${LOG_FILE}"
echo "========================================="

# =============================================================================
# Cache Directory Configuration
# =============================================================================
CACHE_DIR="/home/huawei/h00925030/inductor_cache"

# Set cache environment variables
export ACL_OP_COMPILER_CACHE_DIR="${CACHE_DIR}/acl_op_compiler"
export TORCHINDUCTOR_CACHE_DIR="${CACHE_DIR}/torchinductor"
export TRITON_CACHE_DIR="${CACHE_DIR}/triton"
export ASCEND_CACHE_PATH="${CACHE_DIR}/ascend"

# =============================================================================
# Cache Cleanup Function
# =============================================================================
cleanup_cache() {
    echo "=========================================="
    echo "Cleaning up cache directories..."
    echo "=========================================="
    rm -rf "${CACHE_DIR}"
    mkdir -p "${CACHE_DIR}/acl_op_compiler"
    mkdir -p "${CACHE_DIR}/torchinductor"
    mkdir -p "${CACHE_DIR}/triton"
    mkdir -p "${CACHE_DIR}/ascend"
    echo "Cache directories cleaned and recreated at: ${CACHE_DIR}"
    echo ""
}

# Cleanup cache before running benchmarks
cleanup_cache | tee -a "${LOG_FILE}"

echo "Cache environment variables:"
echo "  ACL_OP_COMPILER_CACHE_DIR=${ACL_OP_COMPILER_CACHE_DIR}"
echo "  TORCHINDUCTOR_CACHE_DIR=${TORCHINDUCTOR_CACHE_DIR}"
echo "  TRITON_CACHE_DIR=${TRITON_CACHE_DIR}"
echo "  ASCEND_CACHE_PATH=${ASCEND_CACHE_PATH}"
echo "" | tee -a "${LOG_FILE}"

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
echo "=== Torchbench FP32 ===" | tee -a "${LOG_FILE}"
echo "Running triton..." | tee -a "${LOG_FILE}"
python benchmark_scripts/test.py --suites torchbench --dtype fp32 --inductor-backend triton --output "${OUTPUT_DIR}/npu_torchbench_fp32_triton.csv" 2>&1 | tee -a "${LOG_FILE}"
echo "Running dvm..." | tee -a "${LOG_FILE}"
python benchmark_scripts/test.py --suites torchbench --dtype fp32 --inductor-backend dvm --output "${OUTPUT_DIR}/npu_torchbench_fp32_dvm.csv" 2>&1 | tee -a "${LOG_FILE}"
echo "Running mlir..." | tee -a "${LOG_FILE}"
python benchmark_scripts/test.py --suites torchbench --dtype fp32 --inductor-backend mlir --output "${OUTPUT_DIR}/npu_torchbench_fp32_mlir.csv" 2>&1 | tee -a "${LOG_FILE}"

echo "" | tee -a "${LOG_FILE}"
echo "=== TIMM FP32 ===" | tee -a "${LOG_FILE}"
echo "Running triton..." | tee -a "${LOG_FILE}"
python benchmark_scripts/test.py --suites timm --dtype fp32 --inductor-backend triton --output "${OUTPUT_DIR}/npu_timm_fp32_triton.csv" 2>&1 | tee -a "${LOG_FILE}"
echo "Running dvm..." | tee -a "${LOG_FILE}"
python benchmark_scripts/test.py --suites timm --dtype fp32 --inductor-backend dvm --output "${OUTPUT_DIR}/npu_timm_fp32_dvm.csv" 2>&1 | tee -a "${LOG_FILE}"
echo "Running mlir..." | tee -a "${LOG_FILE}"
python benchmark_scripts/test.py --suites timm --dtype fp32 --inductor-backend mlir --output "${OUTPUT_DIR}/npu_timm_fp32_mlir.csv" 2>&1 | tee -a "${LOG_FILE}"

echo "" | tee -a "${LOG_FILE}"
echo "All benchmarks completed!" | tee -a "${LOG_FILE}"

echo "" | tee -a "${LOG_FILE}"
echo "=== Merging results to Excel ===" | tee -a "${LOG_FILE}"
python /home/huawei/h00925030/merge_results.py --output "${OUTPUT_DIR}/npu_benchmark_results.xlsx" 2>&1 | tee -a "${LOG_FILE}"

echo "" | tee -a "${LOG_FILE}"
echo "========================================="
echo "Benchmark Run Completed: $(date)"
echo "Output Directory: ${OUTPUT_DIR}"
echo "Log File: ${LOG_FILE}"
echo "Final Excel: ${OUTPUT_DIR}/npu_benchmark_results.xlsx"
echo "=========================================" | tee -a "${LOG_FILE}"
