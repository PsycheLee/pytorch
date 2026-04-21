#!/bin/bash
export ASCEND_RT_VISIBLE_DEVICES=0

python train_sd3.py \
    --model_path "/path/to/sd3/stable-diffusion-3-medium-diffusers" \
    --data_path "/path/to/sdxl/dataset/train-00000-of-00001.parquet" \
    --output_dir "./sd3-finetuned" \
    --num_epochs 1 \
    --max_steps 100 \
    --batch_size 1 \
    --use_bf16  \
    --enable_profiler \
    --profiler_start_step 5 \
    --profiler_end_step 7 \
    --profiler_save_path $LOG_DIR \
    --dataloader_num_workers 8 \
    --npu-backend "mlir" \
    --enable_compile 2>&1 | tee compile.log