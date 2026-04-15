#!/usr/bin/env bash
set -euo pipefail

export ASCEND_RT_VISIBLE_DEVICES=0

MODEL_PATH="pathto/Mamba-Codestral-7B-v0.1"
DATA_FILE="./c4_demo.jsonl"
OUTPUT_DIR="./mamba_codestral_lora"

EPOCHS=3
BATCH_SIZE=1
GRADIENT_ACCUMULATION_STEPS=1
LEARNING_RATE=1e-4
MAX_SEQ_LENGTH=256

LORA_R=16
LORA_ALPHA=32
LORA_DROPOUT=0.1

MAX_STEPS=20

# 默认值为 true
ENABLE_COMPILE="${ENABLE_COMPILE:-true}"

START_PROF=8
END_PROF=10

# ================= 配置生成开始 =================

# 1. 生成时间戳 (格式：20260321143400)
TIMESTAMP=$(date +%Y%m%d%H%M%S)

# 2. 根据 ENABLE_COMPILE 确定日志前缀 (true->compile, false->eager)
if [ "${ENABLE_COMPILE}" = "true" ]; then
    COMPILE_TAG="compile"
else
    COMPILE_TAG="eager"
fi

# 3. 创建日志目录
mkdir -p ./logs

# 4. 定义日志文件路径
LOG_FILE="./logs/${COMPILE_TAG}_${TIMESTAMP}.log"

# 5. 条件设置 TORCHINDUCTOR_CACHE_DIR
if [ "${ENABLE_COMPILE}" = "true" ]; then
    mkdir -p ./torchinductor
    export TORCHINDUCTOR_CACHE_DIR="./torchinductor/${TIMESTAMP}"
    CACHE_INFO="TORCHINDUCTOR_CACHE_DIR: ${TORCHINDUCTOR_CACHE_DIR}"
else
    # false 时不导出该变量
    CACHE_INFO="TORCHINDUCTOR_CACHE_DIR: Not set (eager mode)"
fi

# ================= 配置生成结束 =================

CMD=(
  python train_mamba2.py
  --model_path "${MODEL_PATH}"
  --data_file "${DATA_FILE}"
  --output_dir "${OUTPUT_DIR}"
  --epochs "${EPOCHS}"
  --batch_size "${BATCH_SIZE}"
  --gradient_accumulation_steps "${GRADIENT_ACCUMULATION_STEPS}"
  --learning_rate "${LEARNING_RATE}"
  --max_seq_length "${MAX_SEQ_LENGTH}"
  --lora_r "${LORA_R}"
  --lora_alpha "${LORA_ALPHA}"
  --lora_dropout "${LORA_DROPOUT}"
  --max_steps "${MAX_STEPS}"
  --enable_profiler
  --profiler_start_step "${START_PROF}"
  --profiler_end_step "${END_PROF}"
  --npu-backend "mlir"
)

if [ "${ENABLE_COMPILE}" = "true" ]; then
  CMD+=(--enable_compile)
fi

# 将运行命令信息同时输出到屏幕和日志文件
echo "Running command:" | tee -a "${LOG_FILE}"
printf '%q ' "${CMD[@]}" | tee -a "${LOG_FILE}"
echo | tee -a "${LOG_FILE}"
echo "Log file: ${LOG_FILE}" | tee -a "${LOG_FILE}"
echo "${CACHE_INFO}" | tee -a "${LOG_FILE}"

# 执行命令并将标准输出和标准错误重定向追加到日志文件
"${CMD[@]}" 2>&1 | tee -a "${LOG_FILE}"