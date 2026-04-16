# MMOE 推理
 	 
本 README 说明如何使用 **MMOE** 模型进行推理（含 eager / torch.compile 两种模式）。
在运行完成后输出
---

## 目录

- [1. 数据集处理](#1-数据集处理)
- [2. 模型推理](#2-模型推理)
    - [2.1 eager mode（默认）](#21-eager-mode默认)
    - [2.2 启用 torch.compile（可选）](#22-启用-torch.compile可选)
    - [4.3 采集 profile文件（可选）](#43-采集profile文件可选)
---

## 1. 数据集处理

### 数据集获取

推理数据集来自 https://tianchi.aliyun.com/dataset/408 Ali-CPP数据集，需做如下处理：
1. 下载数据集，存放至当前目录下alicpp文件夹中
2. 后续流程参考：https://gitee.com/ascend/RecSDK/blob/develop_torch_benchmark/torch_examples_benchmark/model_zoo/README.md

执行完成后数据会默认生成至aliccp_out目录下。

### 环境提示

本项目依赖已整理到 `requirements.txt`，可直接安装：

```bash
pip install -r ./requirements.txt
```

## 2. 模型推理

推理脚本：`mmoe.py`

### 2.1 eager mode（默认）

```bash
python mmoe.py
```

### 2.2 启用 `torch.compile`（可选）

脚本已支持 `--enable_compile` 这样的开关，开启方式为：

```bash
python mmoe.py \
--enable_compile
```

### 2.3 采集profile文件（可选）

脚本已支持 `--enable_profiler` 这样的开关，开启方式为：

```bash
python mmoe.py \
  --enable_profiler \
  --profiler_start_step 5 \
  --profiler_end_step 6 \
```
可以通过 `--profiler_start_step ` 和 `--profiler_end_step` 分别设置profile开始和结束步数。