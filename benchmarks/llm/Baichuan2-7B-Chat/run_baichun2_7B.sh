export ASCEND_RT_VISIBLE_DEVICES=0
export TORCH_COMPILE_DEBUG=1

python train_baichuan2_7B.py \
  --model_path "your model path" \
  --data_path "dataset path" \
  --output_dir "./baichuan2-finetuned" \
  --num_epochs 3 \
  --max_steps 100 \
  --batch_size 1 \
  --learning_rate 2e-5 \
  --max_length 1024 \
  --use_lora \
  --use_bf16 \
  --gradient_checkpointing \
  --enable_compile \
  --npu-backend "mlir" \
  --enable_profiler