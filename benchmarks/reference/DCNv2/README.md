# DCNv2 微调训练

本 README 说明如何使用 **DCNv2** 模型权重，完成数据下载、预处理与训练启动（含 eager / torch.compile 两种模式）。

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

```bash
git clone https://github.com/Prayforhanluo/CTR_Algorithm.git
cd CTR_Algorithm
git apply ../dcnv2.patch
```

### 环境提示

本项目依赖已整理到 `requirements.txt`，可直接安装：

```bash
pip install -r ../utils/requirements.txt
```

## 2. 数据获取

训练数据集来自 CTR_Algorithm 仓库示例数据：

- `CTR_Algorithm/data/data.csv`  
  https://github.com/Prayforhanluo/CTR_Algorithm/tree/main/data

无需单独下载

## 3. 数据预处理

在`AmazonDataPreprocess.py`中已经对数据进行了处理


## 4. 模型训练

训练脚本：`run_dcn.py`

### 4.1 eager mode（默认）

```bash
python run_dcn.py
```

### 4.2 启用 `torch.compile`（可选）

脚本已支持 `--enable_compile` 这样的开关，开启方式为：

```bash
python run_dcn.py \
  --enable_compile
```