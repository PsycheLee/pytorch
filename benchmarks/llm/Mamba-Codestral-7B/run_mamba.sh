#!/usr/bin/env bash

export ASCEND_RT_VISIBLE_DEVICES=0
export TORCHINDUCTOR_CACHE_DIR="./cache"
export TORCH_COMPILE_DEBUG=1

rm -rf ./cache/*
mkdir -p ./cache logs

python train_mamba2.py \
  --model_path "pathto/Mamba-Codestral-7B-v0.1" \
  --data_file "./c4_demo.jsonl" \
  --output_dir "./mamba_codestral_lora" \
  --epochs 3 \
  --batch_size 1 \
  --gradient_accumulation_steps 1 \
  --learning_rate 1e-4 \
  --max_seq_length 256 \
  --lora_r 16 \
  --lora_alpha 32 \
  --lora_dropout 0.1 \
  --max_steps 200 \
  --enable_compile \
  --enable_profiler \
  --profiler_start_step 5 \
  --profiler_end_step 7 \
  --npu-backend "mlir" \
  > logs/train_mamba2.log 2>&1