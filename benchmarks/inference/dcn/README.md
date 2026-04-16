# DCNv2 推理
 	 
本 README 说明如何使用 **DCNv2** 模型进行推理（含 eager / torch.compile 两种模式）。

---

## 目录

- [1. 模型权重](#1-模型权重)
- [2. 模型推理](#2-模型推理)
    - [2.1 eager mode（默认）](#21-eager-mode默认)
    - [2.2 启用 torch.compile（可选）](#22-启用-torch.compile可选)
    - [4.3 采集profile文件（可选）](#43-采集profile文件可选)
---

## 1. 模型文件

```bash
git clone https://github.com/Prayforhanluo/CTR_Algorithm.git
git apply dcnv2.patch
```

### 数据集获取

推理数据集来自 CTR_Algorithm 仓库示例数据：

- `CTR_Algorithm/data/data.csv`  
https://github.com/Prayforhanluo/CTR_Algorithm/tree/main/data

无需单独下载


## 2. 模型推理

推理脚本：`dcnv2.py`

### 2.1 eager mode（默认）

```bash
python run_dcn.py
```

### 2.2 启用 `torch.compile`（可选）

脚本已支持 `--enable_compile` 这样的开关，开启方式为：

```bash
python run_dcn.py \
--enable_compile
```

### 2.3 采集profile文件（可选）

脚本已支持 `--enable_profiler` 这样的开关，开启方式为：

```bash
python run_dcn.py \
  --enable_profiler \
  --profiler_start_step 5 \
  --profiler_end_step 6 \
```
可以通过 `--profiler_start_step ` 和 `--profiler_end_step` 分别设置profile开始和结束步数。