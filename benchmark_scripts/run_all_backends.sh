#!/bin/bash
# Run benchmarks for all three backends: mlir, dvm, triton

cd /home/huawei/h00925030/benchmark_scripts

echo "=========================================="
echo "Running fp32 benchmarks for all backends"
echo "=========================================="

# Run mlir backend
echo ""
echo "[1/3] Running MLIR backend..."
python test.py --suites torchbench timm --dtype fp32 --inductor-backend mlir --output results/npu_benchmark_results.csv

# Run dvm backend
echo ""
echo "[2/3] Running DVM backend..."
python test.py --suites torchbench timm --dtype fp32 --inductor-backend dvm --output results/npu_benchmark_results.csv

# Run triton backend
echo ""
echo "[3/3] Running Triton backend..."
python test.py --suites torchbench timm --dtype fp32 --inductor-backend triton --output results/npu_benchmark_results.csv

echo ""
echo "=========================================="
echo "All benchmarks completed!"
echo "Results saved in results/"
ls -la results/
echo "=========================================="
