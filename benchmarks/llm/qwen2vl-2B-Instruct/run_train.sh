#!/usr/bin/env bash
# ============================================================
#  Qwen2-VL 2B 单卡训练拉起脚本
#  用法：bash run_train.sh
# ============================================================

set -euo pipefail

# ---------- 环境变量 ----------
export ASCEND_RT_VISIBLE_DEVICES=0
export TORCH_COMPILE_DEBUG=1

MODEL_PATH=${MODEL_PATH:-"path/Qwen2VL-2B-instruct"}
TRAIN_DATA=${TRAIN_DATA:-"path/train_data_0.json"}
IMAGE_DIR=${IMAGE_DIR:-"path/cc12m_dataset_images"}
OUTPUT_DIR=${OUTPUT_DIR:-"./qwen2vl_output"}
MAX_LENGTH=${MAX_LENGTH:-2048}
MAX_STEPS=${MAX_STEPS:-100}
NUM_EPOCHS=${NUM_EPOCHS:-3}
BATCH_SIZE=${BATCH_SIZE:-1}
GRAD_ACCUM=${GRAD_ACCUM:-1}
LR=${LR:-"2e-5"}
USE_LORA=${USE_LORA:-"false"}
FREEZE_VISION=${FREEZE_VISION:-"true"}
USE_COMPILE=${USE_COMPILE:-"true"}
USE_BF16=${USE_BF16:-"false"}
ENABLE_PROFILER=${ENABLE_PROFILER:-"true"}
PROFILER_START_STEP_SIMPLE=${PROFILER_START_STEP_SIMPLE:-10}
PROFILER_END_STEP_SIMPLE=${PROFILER_END_STEP_SIMPLE:-11} 
DATA_REPEAT=${DATA_REPEAT:-1}
MIN_PIXELS=${MIN_PIXELS:-200704}   # 256 * 28 * 28
MAX_PIXELS=${MAX_PIXELS:-1003520}  # 1280 * 28 * 28

mkdir -p log
TIMESTAMP=$(date +%Y%m%d%H%M%S)

# 根据 USE_COMPILE 动态设置 Inductor 缓存目录
if [ "${USE_COMPILE}" == "true" ]; then
    export TORCHINDUCTOR_CACHE_DIR="./torchinductor/${TIMESTAMP}"
    mkdir -p "${TORCHINDUCTOR_CACHE_DIR}"
fi

if [ "${USE_COMPILE}" == "true" ]; then
    COMPILE_TAG="compile"
else
    COMPILE_TAG="nocompile"
fi

LOG_FILE="log/train_${COMPILE_TAG}_${TIMESTAMP}.log"
exec > >(tee -a "$LOG_FILE") 2>&1
echo "日志文件：${LOG_FILE}"

echo "============================================================"
echo "  Qwen2-VL 2B 单卡训练"
echo "============================================================"
echo "  模型路径：       ${MODEL_PATH}"
echo "  训练数据：       ${TRAIN_DATA}"
echo "  图片目录：       ${IMAGE_DIR}"
echo "  输出目录：       ${OUTPUT_DIR}"
echo "  最大序列长度：   ${MAX_LENGTH}"
echo "  训练轮数：       ${NUM_EPOCHS}"
echo "  Batch Size:     ${BATCH_SIZE}"
echo "  梯度累积步数：   ${GRAD_ACCUM}"
echo "  学习率：         ${LR}"
echo "  使用 LoRA:      ${USE_LORA}"
echo "  冻结视觉塔：     ${FREEZE_VISION}"
echo "  torch.compile:  ${USE_COMPILE}"
if [ "${USE_COMPILE}" == "true" ]; then
    echo "  Inductor Cache: ${TORCHINDUCTOR_CACHE_DIR}"
else
    echo "  Inductor Cache: Disabled"
fi
echo "  BF16:           ${USE_BF16}"
echo "  数据重复次数：   ${DATA_REPEAT}"
echo "  MIN_PIXELS:     ${MIN_PIXELS}"
echo "  MAX_PIXELS:     ${MAX_PIXELS}"
echo "  NPU:            ${ASCEND_RT_VISIBLE_DEVICES}"
echo "============================================================"

python train_qwen2vl.py \
    --model_name_or_path  "${MODEL_PATH}"  \
    --train_data_path     "${TRAIN_DATA}"  \
    --image_folder        "${IMAGE_DIR}"   \
    --output_dir          "${OUTPUT_DIR}"  \
    --max_length          "${MAX_LENGTH}"  \
    --num_train_epochs    "${NUM_EPOCHS}"  \
    --per_device_train_batch_size "${BATCH_SIZE}" \
    --gradient_accumulation_steps "${GRAD_ACCUM}" \
    --learning_rate       "${LR}"          \
    --use_lora            "${USE_LORA}"    \
    --freeze_vision_tower "${FREEZE_VISION}" \
    --use_compile         "${USE_COMPILE}" \
    --max_steps           "${MAX_STEPS}" \
    --bf16                "${USE_BF16}"    \
    --data_repeat         "${DATA_REPEAT}" \
    --min_pixels          "${MIN_PIXELS}"  \
    --max_pixels          "${MAX_PIXELS}"  \
    --enable_profiler     "${ENABLE_PROFILER}" \
    --profiler_start_step "${PROFILER_START_STEP_SIMPLE}" \
    --profiler_end_step   "${PROFILER_END_STEP_SIMPLE}" \
    --npu-backend "mlir"

echo ""
echo "训练完成！模型保存在：${OUTPUT_DIR}/final"