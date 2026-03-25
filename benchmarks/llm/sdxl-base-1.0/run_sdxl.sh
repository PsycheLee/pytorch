#!/bin/bash
os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "2"

MODEL_PATH="stabilityai/stable-diffusion-xl-base-1___0"
DATA_PATH="dataset/train-00000-of-00001.parquet"
export ASCEND_RT_VISIBLE_DEVICES=2

python /home/lihui/workspace/sdxl_new/train_sdxl.py \
    --model_path $MODEL_PATH \
    --data_path $DATA_PATH \
    --output_dir $OUTPUT_DIR \
    --max_steps 200 \
    --batch_size 1 \
    --learning_rate 1e-5 \
    --lora_rank 8 \
    --resolution 1024 \
    --use_bf16 \
    --enable_profiler \
    --profiler_start_step 20 \
    --profiler_end_step 25 \
    --profiler_save_path $LOG_DIR \
    --dataloader_num_workers 8 \
    --enable_compile 2>&1 | tee mlir.log