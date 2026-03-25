#!/bin/bash
os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "2"

python train_sd3.py \
    --model_path "/home/lihui/workspace/sd3/stable-diffusion-3-medium-diffusers" \
    --data_path "/home/lihui/workspace/sdxl/dataset/train-00000-of-00001.parquet" \
    --output_dir "./sd3-finetuned" \
    --num_epochs 1 \
    --max_steps 100 \
    --batch_size 1 \
    --use_bf16  \
    --dataloader_num_workers 8 \
    --enable_compile 2>&1 | tee compile.log