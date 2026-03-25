# SDXL 微调训练

本 README 说明如何使用 **SD3** 模型权重，完成数据下载、预处理与训练启动（含 eager / torch.compile 两种模式）。

---

## 目录

- [SDXL 微调训练](#sdxl-微调训练)
  - [目录](#目录)
  - [1. 模型权重](#1-模型权重)
    - [环境提示](#环境提示)
  - [2. 数据获取](#2-数据获取)
  - [3. 模型训练](#3-模型训练)
    - [3.1 eager mode（默认）](#31-eager-mode默认)
    - [3.2 启用 `torch.compile`（可选）](#32-启用-torchcompile可选)

---

## 1. 模型权重

- Hugging Face 模型：**stabilityai/stable-diffusion-3-medium-diffusers**  
  https://huggingface.co/stabilityai/stable-diffusion-3-medium-diffusers

### 环境提示

本项目依赖已整理到 `requirements.txt`，可直接安装：

```bash
pip install -r ../utils/requirements.txt
```

## 2. 数据获取

训练数据集链接如下：

https://huggingface.co/datasets/AdamLucek/oldbookillustrations-small/tree/main/data

## 3. 模型训练

训练脚本：`run_sd3.sh`

开始训练前，请修改脚本中的路径参数：

- 模型权重路径
- 训练数据路径

### 3.1 eager mode（默认）

```bash
bash run_sd3.sh
```

### 3.2 启用 `torch.compile`（可选）

脚本已支持 `--enable_compile` 这样的开关，开启方式为：

```bash
bash run_sd3.sh \
  --enable_compile
```