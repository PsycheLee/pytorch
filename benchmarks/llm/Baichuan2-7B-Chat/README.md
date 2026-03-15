# Baichuan2-7B-Chat 微调训练（Alpaca-ZH Demo）

本 README 说明如何使用 **Baichuan2-7B-Chat** 模型权重，结合 **LlamaFactory** 提供的 `alpaca_zh_demo.json` 示例数据，完成数据下载、预处理与训练启动（含 eager / torch.compile 两种模式）。

---

## 目录

- [1. 模型权重](#1-模型权重)
- [2. 数据获取](#2-数据获取)
- [3. 数据预处理](#3-数据预处理)
- [4. 模型训练](#4-模型训练)
  - [4.1 eager mode（默认）](#41-eager-mode默认)
  - [4.2 启用 torchcompile（可选）](#42-启用-torchcompile可选)

---

## 1. 模型权重

- Hugging Face 模型：**baichuan-inc/Baichuan2-7B-Chat**  
  https://huggingface.co/baichuan-inc/Baichuan2-7B-Chat

### 环境提示

本项目依赖已整理到 `requirements.txt`，可直接安装：

```bash
pip install -r ../utils/requirements.txt
```

## 2. 数据获取

训练数据集来自 LlamaFactory 仓库示例数据：

- `alpaca_zh_demo.json`  
  https://github.com/hiyouga/LlamaFactory/blob/main/data/alpaca_zh_demo.json

建议直接下载 raw 文件到本地：

```bash
wget -O alpaca_zh_demo.json \
https://raw.githubusercontent.com/hiyouga/LlamaFactory/main/data/alpaca_zh_demo.json
```

## 3. 数据预处理

本项目提供 `preprocess.py`，用于把 Alpaca 格式（`instruction`/`input`/`output`）转换为 Baichuan 常用的 `conversations` 格式。

### 命令

```bash
python preprocess.py -i alpaca_zh_demo.json -o train.json
```

## 4. 模型训练

训练脚本：`run_baichuan2_7B.sh`

开始训练前，请修改脚本中的路径参数：

- 模型权重路径（本地目录或 HF cache 路径）
- 训练数据路径（预处理后的 `train.json`）

### 4.1 eager mode（默认）

```bash
bash run_baichuan2_7B.sh
```

### 4.2 启用 `torch.compile`（可选）

如果你的脚本已支持 `--enable_compile` 这样的开关，则可用：

```bash
bash run_baichuan2_7B.sh \
  --enable_compile
```