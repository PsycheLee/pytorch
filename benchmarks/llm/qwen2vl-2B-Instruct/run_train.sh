#!/usr/bin/env bash

export TORCHINDUCTOR_CACHE_DIR="./cache"
export ASCEND_RT_VISIBLE_DEVICES=0
export TORCH_COMPILE_DEBUG=1

rm -rf ./cache/*
mkdir -p ./cache logs

python train_qwen2vl.py \
  --model_name_or_path "path/Qwen2VL-2B-instruct" \
  --train_data_path "path/train_data_0.json" \
  --image_folder "path/cc12m_dataset_images" \
  --output_dir "./qwen2vl_output" \
  --num_train_epochs 3 \
  --max_steps 200 \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 1 \
  --learning_rate 2e-5 \
  --max_length 2048 \
  --use_lora false \
  --freeze_vision_tower true \
  --use_compile true \
  --bf16 true \
  --data_repeat 1 \
  --min_pixels 200704 \
  --max_pixels 1003520 \
  --enable_profiler true \
  --profiler_start_step 5 \
  --profiler_end_step 7 \
  --npu-backend "mlir" \
  > logs/train_qwen2vl.log 2>&1