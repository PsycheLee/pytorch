# train_mamba_codestral_lora_no_quant.py
"""
Mamba-Codestral-7B-v0.1 单卡LoRA微调脚本 - 无量化版本
使用纯LoRA训练，去除4bit量化
"""
import os
import sys
import logging
from pathlib import Path
import argparse
import torch
import torch_npu
import time
from datasets import Dataset as HFDataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    default_data_collator,
    TrainerCallback,
)
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
)
sys.path.append(str(Path(__file__).parent.parent))
from utils.utils import TimingCallback, get_profile, detect_device_type

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

MODEL_NAME = "Mamba2"
TARGET_MODULES = ["x_proj", "in_proj"]

def patch_remove_ops_from_generate_list(op_names=None):
    try:
        import torch
        from torch_npu._inductor.ascend_npu_ir.ascend_npu_ir import config as anir_config

        if not op_names:
            print("[patch] No op names provided, nothing to do.")
            return

        for name in op_names:
            parts = name.split(".")
            op = torch.ops
            for p in parts:
                op = getattr(op, p)

            if op in anir_config.GENERATE_LIST:
                anir_config.GENERATE_LIST.remove(op)
                print(f"[patch] Successfully removed {name} from GENERATE_LIST.")
            else:
                print(f"[patch] {name} not found in GENERATE_LIST (maybe already removed).")

    except Exception as e:
        print(f"[patch] Failed to modify GENERATE_LIST: {e}")

def setup_environment():
    """环境设置，优化内存使用"""
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    # 如果有需要，可以设置其他环境变量
    # os.environ["CUDA_LAUNCH_BLOCKING"] = "1"  # 调试用

def parse_args():
    parser = argparse.ArgumentParser(description="Mamba Codestral LoRA finetune")

    parser.add_argument("--model_path", type=str, default="/home/zhangyican/workspace/q4_data/Mamba-Codestral-7B-v0.1", help="基础模型路径")
    parser.add_argument("--data_file", type=str, default="./c4_demo.jsonl", help="训练数据文件路径")
    parser.add_argument("--output_dir", type=str, default="./mamba_codestral_lora_no_quant", help="输出目录")
    parser.add_argument("--epochs", type=int, default=3, help="训练轮数")
    parser.add_argument("--batch_size", type=int, default=1, help="单卡 batch size")
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1, help="梯度累积步数")
    parser.add_argument("--learning_rate", type=float, default=1e-4, help="学习率")
    parser.add_argument("--max_seq_length", type=int, default=256, help="最大序列长度")
    parser.add_argument("--lora_r", type=int, default=16, help="LoRA rank")
    parser.add_argument("--lora_alpha", type=int, default=32, help="LoRA alpha")
    parser.add_argument("--lora_dropout", type=float, default=0.1, help="LoRA dropout")
    parser.add_argument("--max_steps", type=int, default=100, help="最大训练步数")
    parser.add_argument("--device", type=str, default="npu:0", help="NPU 设备，如 npu:0 / npu:6")
    parser.add_argument("--enable_compile", action="store_true", help="是否启用 torch.compile")
    parser.add_argument("--enable_profiler", action="store_true")
    parser.add_argument("--profiler_save_path", type=str, default="./profile")
    parser.add_argument("--profiler_start_step", type=int, default=5,
                       help="Output directory for trained model")
    parser.add_argument("--profiler_end_step", type=int, default=6,
                    help="Output directory for trained model")
    parser.add_argument("--npu-backend", type=str, default="mlir")

    return parser.parse_args()

def main():
    args = parse_args()
    detect_device_type(args.npu_backend)
    patch_remove_ops_from_generate_list(["aten.permute"])
    seed = 2
    torch.manual_seed(seed)
    torch.npu.manual_seed(seed)
    s = torch_npu.npu.get_rng_state()

    torch_npu.npu.set_rng_state(s)
    # 1. 环境设置
    setup_environment()
    print("环境设置完成")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "npu")
    torch_npu.npu.set_device(device)

    # 2. 加载tokenizer
    print(f"加载tokenizer从: {args.model_path}")
    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        use_fast=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # 3. 加载基础模型 - 无量化
    print(f"加载基础模型从: {args.model_path} (无量化)")
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,  # 使用bfloat16精度
        trust_remote_code=True,
        # device_map="auto",
        use_cache=False,  # 禁用缓存以节省显存
    )
    
    # 4. 启用梯度检查点（节省显存）
    base_model.gradient_checkpointing_enable()
    
    # 5. 配置LoRA - 直接在全精度模型上应用
    print(f"配置LoRA，目标模块: {TARGET_MODULES}")
    peft_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=TARGET_MODULES,
        bias="none",
    )
    
    # 6. 应用LoRA
    print("在模型上附加LoRA适配器...")
    peft_model = get_peft_model(base_model, peft_config)
    peft_model.print_trainable_parameters()  # 打印可训练参数数量
    
    peft_model.to(device)
    
    # 8. 准备数据集（简化版）
    print("准备数据集...")
    from datasets import load_dataset
    dataset = load_dataset(
        "json",
        data_files=args.data_file,
        split="train"
    )
    
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            padding="max_length",
            max_length=args.max_seq_length,
            return_tensors=None
        )
    
    train_dataset = dataset.map(tokenize_function, batched=True, remove_columns=["text"])
    train_dataset = train_dataset.map(lambda x: {"labels": x["input_ids"]}, batched=True)

    if args.enable_compile:
        peft_model = torch.compile(
            peft_model,
            dynamic=False
        )
    
    # 9. 训练配置
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        bf16=True,
        fp16=False,
        save_strategy="steps",
        save_total_limit=2,
        remove_unused_columns=False,
        report_to="none",
        dataloader_pin_memory=False,
        max_grad_norm=0.3,
        logging_dir=f"{args.output_dir}/logs",
    )
    
    mode = "compile" if args.enable_compile else "eager"
    prof=None

    if args.enable_profiler:
        profiling_save_path = args.profiler_save_path + '/' + MODEL_NAME + '/' + mode
        prof = get_profile(args.profiler_start_step, args.profiler_end_step, profiling_save_path)

    timing_callback = TimingCallback(prof, mode) 

    # 10. 初始化Trainer - 传入peft_model
    print("初始化Trainer...")
    trainer = Trainer(
        model=peft_model,
        args=training_args,
        train_dataset=train_dataset,
        tokenizer=tokenizer,
        data_collator=default_data_collator,
        callbacks=[timing_callback],
    )
    
    # 11. 开始训练
    print("开始LoRA训练...")
    trainer.train()

    if args.enable_compile:
        headers, values = torch._dynamo.utils.compile_times("csv")
        for header, value in zip(headers, values):
            if header == "async_compile.wait":
                numbers = [float(num.strip()) for num in value.split(',') if num.strip()]
                op_compile_time = sum(numbers)
        print(f"op_compile_time:{op_compile_time * 1e3} ms", )
    
    # 12. 保存LoRA权重
    print(f"保存LoRA权重到 {args.output_dir}")
    peft_model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    print("训练完成！")

if __name__ == "__main__":
    main()