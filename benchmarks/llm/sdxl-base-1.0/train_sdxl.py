import os
os.environ["ASCEND_RT_VISIBLE_DEVICES"] = "1"
import sys
import torch
import torch_npu
import torch.nn.functional as F
from pathlib import Path
from diffusers import DiffusionPipeline, DDPMScheduler
from peft import LoraConfig, get_peft_model_state_dict
from datasets import load_dataset
from torchvision import transforms
import random
import numpy as np
import argparse
import logging

from torch_npu.contrib import transfer_to_npu

os.environ['TORCHINDUCTOR_NPU_BACKEND'] = 'mlir'
from torch_npu._inductor.ascend_npu_ir.ascend_npu_ir.npu.utils import logger

# 引入 Hugging Face Trainer 相关模块
from transformers import Trainer, TrainingArguments

# ===== 导入 utils.py 中的方法和类 (假设与你的环境一致) =====
sys.path.append(str(Path(__file__).parent.parent)) 
from utils import (
    TimingCallback, 
    get_profile,
    detect_device_type
)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# lihui debug, 报错：TypeError: npu_geglu_backward_meta() missing 2 required positional arguments: 'dim' and 'approximate'
import diffusers.models.activations as activations

# 修复后的 GEGLU patch
def patched_geglu_forward(self, hidden_states):
    # 1. 必须保留原有的线性投影层 (缺失这个会导致维度报错)
    proj = self.proj(hidden_states)
    
    # 2. 使用切片代替 .chunk()，打破 torch_npu 的 MLIR 算子融合规则
    # 从而完美绕过 npu_geglu_backward_meta 的 bug
    half_dim = proj.shape[-1] // 2
    hidden_states_split = proj[..., :half_dim]
    gate = proj[..., half_dim:]
    
    # 3. 标准的 gelu + mul
    return hidden_states_split * F.gelu(gate)

# 替换原方法
activations.GEGLU.forward = patched_geglu_forward

# ======================
# 1. 辅助函数与自定义类
# ======================
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True, warn_only=True)
    
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# 自定义 collate_fn
def custom_collate_fn(examples):
    pixel_values = torch.stack([example["pixel_values"] for example in examples])
    texts = [example["text"] for example in examples]
    return {"pixel_values": pixel_values, "text": texts}

# ===== 自定义 SDXL Trainer =====
class SDXLTrainer(Trainer):
    def __init__(self, pipe, noise_scheduler, resolution, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.pipe = pipe
        self.noise_scheduler = noise_scheduler
        self.resolution = resolution

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None, **kwargs):
        # model 在这里即为我们要训练的 UNet
        device = model.device
        model_dtype = model.dtype
        
        pixel_values = inputs["pixel_values"].to(device, dtype=model_dtype)
        prompts = inputs["text"]
        bsz = pixel_values.shape[0]
        
        # ===== 1. SDXL Prompt Encode =====
        with torch.no_grad():
            prompt_embeds, _, pooled_prompt_embeds, _ = self.pipe.encode_prompt(
                prompt=prompts,
                device=device,
                num_images_per_prompt=1,
                do_classifier_free_guidance=False
            )

        # ===== 2. VAE Encode =====
        with torch.no_grad():
            latents = self.pipe.vae.encode(pixel_values).latent_dist.mode()
            # 使用 pipe 中自带的 scaling_factor (通常 SDXL 是 0.13025)
            latents = latents * self.pipe.vae.config.scaling_factor

        # ===== 3. 加噪 (DDPM) =====
        noise = torch.randn_like(latents)
        timesteps = torch.randint(
            0, self.noise_scheduler.config.num_train_timesteps, (bsz,), device=device
        ).long()
        
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)

        # ===== 4. SDXL 必须的 time_ids =====
        # 根据你的分辨率动态生成 time_ids
        add_time_ids = torch.tensor(
            [[self.resolution, self.resolution, 0, 0, self.resolution, self.resolution]] * bsz,
            device=device,
            dtype=model_dtype
        )

        # ===== 5. UNet 前向传播 =====
        noise_pred = model(
            noisy_latents,
            timesteps,
            encoder_hidden_states=prompt_embeds,
            added_cond_kwargs={
                "text_embeds": pooled_prompt_embeds,
                "time_ids": add_time_ids,
            }
        ).sample

        # 计算 MSE 损失
        loss = F.mse_loss(noise_pred.float(), noise.float(), reduction="mean")

        return (loss, None) if return_outputs else loss


# ======================
# 2. 训练主类
# ======================
class SDXLLoRAFineTuner:
    def __init__(self, args):
        self.args = args
        self.device = detect_device_type() if hasattr(sys.modules[__name__], 'detect_device_type') else "cuda"
        self.dtype = torch.bfloat16 if self.args.use_bf16 else torch.float16
        
        set_seed(self.args.seed)
        self.setup_model()

    def setup_model(self):
        logger.info(f"Loading SDXL model from {self.args.model_path}")
        
        self.pipe = DiffusionPipeline.from_pretrained(
            self.args.model_path,
            torch_dtype=self.dtype,
            variant="fp16",
            use_safetensors=True,
            local_files_only=True
        ).to(self.device)

        self.unet = self.pipe.unet
        self.vae = self.pipe.vae
        self.text_encoder = self.pipe.text_encoder
        self.text_encoder_2 = self.pipe.text_encoder_2
        
        self.noise_scheduler = DDPMScheduler.from_config(self.pipe.scheduler.config)

        # 冻结基础参数
        self.vae.requires_grad_(False)
        self.text_encoder.requires_grad_(False)
        self.text_encoder_2.requires_grad_(False)
        self.unet.requires_grad_(False)

        logger.info("Injecting LoRA adapters into UNet...")
        unet_lora_config = LoraConfig(
            r=self.args.lora_rank,
            lora_alpha=self.args.lora_rank,
            init_lora_weights="gaussian",
            target_modules=["to_k", "to_q", "to_v", "to_out.0"], 
        )

        self.unet.add_adapter(unet_lora_config)

        params_to_optimize = list(filter(lambda p: p.requires_grad, self.unet.parameters()))
        logger.info(f"Trainable params: {sum(p.numel() for p in params_to_optimize)}")

        # Torch Compile
        if self.args.enable_compile:
            logger.info("Compiling UNet model with torch.compile...")
            self.unet = torch.compile(self.unet, dynamic=False)

    def load_and_preprocess_data(self):
        logger.info(f"Loading dataset from {self.args.data_path}")
        dataset = load_dataset("parquet", data_files=self.args.data_path)["train"]

        transform = transforms.Compose([
            transforms.Resize((self.args.resolution, self.args.resolution)),
            transforms.ToTensor(),
            transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
        ])

        def preprocess_transforms(examples):
            pixel_values = []
            for image in examples["image"]:
                if image.mode != "RGB":
                    image = image.convert("RGB")
                pixel_values.append(transform(image))
            
            examples["pixel_values"] = pixel_values
            return examples

        dataset.set_transform(preprocess_transforms)
        return dataset

    def train(self):
        logger.info("Starting SDXL LoRA training...")
        dataset = self.load_and_preprocess_data()

        # Profiler & Callbacks
        callbacks = []
        if self.args.enable_profiler:
            if not os.path.exists(self.args.profiler_save_path):
                os.makedirs(self.args.profiler_save_path)
                
            mod = 'compile' if self.args.enable_compile else 'trainer'
            profiling_save_path = os.path.join(self.args.profiler_save_path, 'sdxl', mod)
            
            prof = get_profile(
                profiler_start_step=self.args.profiler_start_step, 
                profiler_end_step=self.args.profiler_end_step, 
                profiling_save_path=profiling_save_path
            )
            callbacks.append(TimingCallback(profiler=prof, mod=mod))

        # Training Arguments
        training_args = TrainingArguments(
            output_dir=self.args.output_dir,
            max_steps=self.args.max_steps,
            num_train_epochs=self.args.num_epochs,
            per_device_train_batch_size=self.args.batch_size,
            learning_rate=self.args.learning_rate,
            logging_steps=1,
            save_strategy="no",               # 在最后手动保存 LoRA
            remove_unused_columns=False,      # 防止丢弃 text 列
            report_to="tensorboard" if self.args.report_to_tensorboard else "none",
            dataloader_num_workers=self.args.dataloader_num_workers,
            bf16=self.args.use_bf16,
            fp16=not self.args.use_bf16
        )

        trainer = SDXLTrainer(
            pipe=self.pipe,
            noise_scheduler=self.noise_scheduler,
            resolution=self.args.resolution,
            model=self.unet,
            args=training_args,
            train_dataset=dataset,
            data_collator=custom_collate_fn,
            callbacks=callbacks
        )

        train_result = trainer.train()

        # 打印 Compile 时间
        if self.args.enable_compile:
            try:
                headers, values = torch._dynamo.utils.compile_times("csv")
                for header, value in zip(headers, values):
                    if header == "async_compile.wait":
                        numbers = [float(num.strip()) for num in value.split(',') if num.strip()]
                        op_compile_time = sum(numbers)
                print(f"op_compile_time: {op_compile_time * 1e3} ms")
            except Exception as e:
                logger.warning(f"Failed to fetch compile times: {e}")

        # 保存 LoRA (SDXL 使用 unet)
        logger.info(f"Saving LoRA weights to {self.args.output_dir}")
        unet_lora_state_dict = get_peft_model_state_dict(self.unet)
        self.pipe.save_lora_weights(
            save_directory=self.args.output_dir,
            unet_lora_layers=unet_lora_state_dict,
            safe_serialization=True
        )
        
        return train_result.metrics

# ======================
# 3. 主函数与参数解析
# ======================
def main():
    parser = argparse.ArgumentParser(description="Train Stable Diffusion XL LoRA")
    
    # 基础路径参数
    parser.add_argument("--model_path", type=str, required=True, help="Path to the pretrained SDXL model")
    parser.add_argument("--data_path", type=str, required=True, help="Path to training data (parquet file)")
    parser.add_argument("--output_dir", type=str, default="./sdxl_lora_weights", help="Output directory for LoRA weights")
    
    # 训练超参数
    parser.add_argument("--num_epochs", type=int, default=1, help="Number of training epochs")
    parser.add_argument("--max_steps", type=int, default=200, help="Total training steps")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size per device")
    parser.add_argument("--learning_rate", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--lora_rank", type=int, default=8, help="LoRA rank")
    parser.add_argument("--resolution", type=int, default=1024, help="Image resolution for training")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--dataloader_num_workers", type=int, default=0, help="Dataloader workers")
    
    # 精度与加速选项
    parser.add_argument("--use_bf16", action="store_true", help="Use BF16 precision")
    parser.add_argument("--enable_compile", action="store_true", help="Enable torch.compile")
    
    # 性能分析 (Profiler)
    parser.add_argument("--enable_profiler", action="store_true", help="Enable PyTorch profiler")
    parser.add_argument("--profiler_start_step", type=int, default=10, help="Step to start profiler")
    parser.add_argument("--profiler_end_step", type=int, default=15, help="Step to end profiler")
    parser.add_argument("--profiler_save_path", type=str, default="./log", help="Path to save profiler logs")
    
    # 日志记录
    parser.add_argument("--report_to_tensorboard", action="store_true", help="Report to TensorBoard")

    args = parser.parse_args()

    finer_tuner = SDXLLoRAFineTuner(args)
    metrics = finer_tuner.train()

    print("\n" + "="*50)
    print("SDXL LoRA Training completed successfully!")
    print(f"LoRA weights saved to: {args.output_dir}")
    print(f"Final training loss: {metrics.get('train_loss', 'N/A')}")
    print("="*50)

if __name__ == "__main__":
    if "CUDA_VISIBLE_DEVICES" not in os.environ:
        os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        
    main()