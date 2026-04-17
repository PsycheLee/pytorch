# llama3&llama3.2 微调训练

本 README 说明如何使用 **llama3-8B & llama3.2-3B** 模型权重，结合 **LlamaFactory** 提供的 `c4_demo.jsonl` 示例数据，完成数据下载、预处理与训练启动（含 eager / torch.compile 两种模式）。

---

## 目录

- [1. 模型权重](#1-模型权重)
- [2. 数据获取](#2-数据获取)
- [3. 数据预处理](#3-数据预处理)
- [4. 模型训练](#4-模型训练)
  - [4.1 eager mode（默认）](#41-eager-mode默认)
  - [4.2 启用 torchcompile（可选）](#42-启用-torchcompile可选)
  - [4.3 采集profile文件（可选）](#43-采集profile文件可选)
---

## 1. 模型权重

- ModelScope 模型：**llama3-8B**  
  https://modelscope.cn/models/LLM-Research/Meta-Llama-3-8B

- ModelScope 模型：**llama3.2-3B**  
  https://modelscope.cn/models/LLM-Research/Llama-3.2-3B

可在链接页面中模型文件一栏直接下载模型，或使用ModelScope官方推荐SDK下载方式：

```bash
#llama3-8B
from modelscope import snapshot_download
model_dir = snapshot_download('LLM-Research/Meta-Llama-3-8B')


#llama3.2-3B
from modelscope import snapshot_download
model_dir = snapshot_download('LLM-Research/Llama-3.2-3B')
```

### 环境提示

本项目依赖已整理到 `requirements.txt`，可直接安装：

```bash
pip install -r ../utils/requirements.txt
```

## 2. 数据获取

训练数据集来自 LlamaFactory 仓库示例数据，可直接在如下连接获取：

- `c4_demo.json`  
  https://github.com/hiyouga/LlamaFactory/blob/main/data/c4_demo.jsonl

或直接下载 raw 文件到本地：

```bash
wget -O c4_demo.json \
https://github.com/hiyouga/LlamaFactory/blob/main/data/c4_demo.jsonl
```

## 3. 数据预处理

在`train_llama3.py`中已经对数据进行了处理


## 4. 模型训练

训练脚本：`run_llama3.sh`

开始训练前，请修改脚本中的路径参数：

- 模型权重路径
- 训练数据路径

### 4.1 eager mode（默认）

```bash
bash run_llama3.sh
```

### 4.2 启用 `torch.compile`（可选）

脚本已支持 `--enable_compile` 这样的开关，开启方式为：

```bash
bash run_llama3.sh \
  --enable_compile
```

### 4.3 采集profile文件（可选）

脚本已支持 `--enable_profiler` 这样的开关，开启方式为：

```bash
bash run_llama3.sh \
  --enable_profiler \
  --profiler_start_step 5 \
  --profiler_end_step 6 \
```
可以通过 `--profiler_start_step ` 和 `--profiler_end_step` 分别设置profile开始和结束步数。
