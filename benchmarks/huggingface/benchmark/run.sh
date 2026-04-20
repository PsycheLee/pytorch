#!/bin/bash
# # 先清理缓存，再指定缓存路径
rm -rf /home/huawei/g00594152/my_temp_cache
export TORCHINDUCTOR_CACHE_DIR="/home/huawei/g00594152/my_temp_cache/inductor"
export TRITON_CACHE_DIR="/home/huawei/g00594152/my_temp_cache/triton"
export ASCEND_CACHE_PATH="/home/huawei/g00594152/my_temp_cache/cann"

# 全跑warm up 1次，test1次
# source /home/npu_env/bin/activate        && python -m src.benchmark.run_benchmark --all --dtype float32 --inductor-backend mlir --warmup-iters 1  --test-iters 1  --timeout-seconds 3600  --task auto   &>log.log
# source /home/npu_env/bin/activate        && python -m src.benchmark.run_benchmark --all --dtype float32 --inductor-backend triton --warmup-iters 1  --test-iters 1  --timeout-seconds 3600  --task auto   &>log.log
# 单个模型
# source /home/npu_env/bin/activate        && python -m src.benchmark.run_benchmark --model models--Qwen--Qwen3-0.6B --dtype float32 --inductor-backend triton --warmup-iters 3  --test-iters 10  --timeout-seconds 3600  --task auto  &>log.log 


# 正式测试版
source /home/npu_env/bin/activate      && python -m src.benchmark.run_benchmark --all --dtype float32 --inductor-backend triton --warmup-iters 10  --test-iters 50  --timeout-seconds 3600  --task auto  &>logf32_triton.log
source /home/npu_env/bin/activate      && python -m src.benchmark.run_benchmark --all --dtype bf16 --inductor-backend triton --warmup-iters 10  --test-iters 50  --timeout-seconds 3600  --task auto  &>logf16_triton.log
source /home/npu_env/bin/activate      && python -m src.benchmark.run_benchmark --all --dtype float32 --inductor-backend dvm --warmup-iters 10  --test-iters 50  --timeout-seconds 3600  --task auto  &>logf32_dvm.log
source /home/npu_env/bin/activate      && python -m src.benchmark.run_benchmark --all --dtype bf16 --inductor-backend dvm --warmup-iters 10  --test-iters 50  --timeout-seconds 3600  --task auto  &>logf16_dvm.log
source /home/npu_env/bin/activate      && python -m src.benchmark.run_benchmark --all --dtype float32 --inductor-backend mlir --warmup-iters 10  --test-iters 50  --timeout-seconds 3600  --task auto  &>logf32_mlir.log
source /home/npu_env/bin/activate      && python -m src.benchmark.run_benchmark --all --dtype bf16 --inductor-backend mlir --warmup-iters 10  --test-iters 50  --timeout-seconds 3600  --task auto  &>logf16_mlir.log

# # 清理缓存，防止由于cache导致compile时间测不准
rm -rf /home/huawei/g00594152/my_temp_cache