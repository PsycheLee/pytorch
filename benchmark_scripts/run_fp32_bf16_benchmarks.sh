#!/bin/bash
# Run FP32 Triton and BF16 benchmarks with cache cleanup
cd /home/huawei/h00925030

# =============================================================================
# Date and Output Directory Configuration
# =============================================================================
DATE=$(date +%Y%m%d_%H%M%S)
OUTPUT_BASE="/home/huawei/h00925030/benchmark_results"
OUTPUT_DIR="${OUTPUT_BASE}/${DATE}"
LOG_FILE="${OUTPUT_DIR}/run_benchmarks.log"

# Create output directory
mkdir -p "${OUTPUT_DIR}"

echo "========================================="
echo "Benchmark Run Started: $(date)"
echo "Output Directory: ${OUTPUT_DIR}"
echo "Log File: ${LOG_FILE}"
echo "=========================================" | tee -a "${LOG_FILE}"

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

# =============================================================================
# Run Benchmarks
# =============================================================================

run_and_extract() {
    local backend=$1
    local dtype=$2
    local output=$3

    echo "=== ${dtype^^} ${backend^^} ===" | tee -a "${LOG_FILE}"
    cleanup_cache
    python benchmark_scripts/test.py --suites torchbench timm --dtype ${dtype} --inductor-backend ${backend} --output "${output}" 2>&1 | tee -a "${LOG_FILE}"

    # Extract compile_inner_time
    echo "" | tee -a "${LOG_FILE}"
    echo "Extracting compile_inner_time..." | tee -a "${LOG_FILE}"
    python benchmark_scripts/extract_compile_inner.py "${output}" 2>&1 | tee -a "${LOG_FILE}"
}

# FP32 Triton
run_and_extract triton fp32 "${OUTPUT_DIR}/npu_benchmark_fp32_triton.csv"

# BF16 Triton
echo "" | tee -a "${LOG_FILE}"
run_and_extract triton bf16 "${OUTPUT_DIR}/npu_benchmark_bf16_triton.csv"

# BF16 DVM
echo "" | tee -a "${LOG_FILE}"
run_and_extract dvm bf16 "${OUTPUT_DIR}/npu_benchmark_bf16_dvm.csv"

# BF16 MLIR
echo "" | tee -a "${LOG_FILE}"
run_and_extract mlir bf16 "${OUTPUT_DIR}/npu_benchmark_bf16_mlir.csv"

echo "" | tee -a "${LOG_FILE}"
echo "========================================="
echo "Benchmark Run Completed: $(date)"
echo "Output Directory: ${OUTPUT_DIR}"
echo "=========================================" | tee -a "${LOG_FILE}"
