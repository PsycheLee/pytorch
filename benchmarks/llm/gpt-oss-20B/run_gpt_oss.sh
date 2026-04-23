export ASCEND_RT_VISIBLE_DEVICES=3
export TORCH_COMPILE_DEBUG=1
export TORCHINDUCTOR_CACHE_DIR='./cache'
rm -rf ./cache/*

python train_gpt_oss_20B.py \
    --model_path "your model path" \
    --data_path "dataset path" \
    --output_dir "./gpt-oss-finetuned" \
    --num_epochs 3 \
    --max_steps 200\
    --batch_size 1 \
    --learning_rate 2e-5 \
    --max_length 512 \
    --use_lora \
    --use_bf16 \
    --enable_compile \
    --npu-backend "mlir" \
    --enable_profiler \
    --gradient_checkpointing \
    --pad_to_max_length  > logs/train_gpt-oss.log 2>&1