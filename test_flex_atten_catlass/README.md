# FlexAttention CATLASS FAI MVP 测试手册

这些脚本用于验证源码级 Inductor -> CATLASS FAI MVP 链路。

## NPU 环境

预期测试镜像是 `flexatten-910b:v1`。当前共享服务器上使用该镜像启动的容器 `peaceful_lumiere`。

测试依赖 `numpy` 可以安装到一次性目录：

```bash
python3.11 -m pip install --target /tmp/flexatten_pydeps numpy
```

这种方式只写 `/tmp`，不会修改宿主机环境或仓库文件。

## NPU 正确性与性能套件

```bash
source /home/miniconda3/Ascend/cann-8.5.0/set_env.sh
cd /tmp
PYTHONPATH=/tmp/flexatten_pydeps:/home/whzhang/pytorch-flexatten/build/packages \
TORCHINDUCTOR_NPU_CATLASS_DIR=/home/whzhang/catlass-flexatten \
TORCHINDUCTOR_CACHE_DIR=/tmp/flexatten_inductor_cache \
python3.11 /home/whzhang/pytorch-flexatten/test_flex_atten_catlass/run_npu_flexattention_catlass_suite.py --all
```

覆盖范围：

- CATLASS_FAI 与 PyTorch SDPA 对比，标准 contiguous `[1, 8, 128, 128]`。
- CATLASS_FAI 与 PyTorch SDPA 对比，token-major physical layout。
- Triton FlexAttention 与 PyTorch SDPA 对比同样形状。
- 不支持 `head_dim=64` 的 guard 测试。
- eager SDPA、compiled Triton FlexAttention、compiled CATLASS_FAI 的 median/mean/min 延迟。

## FAI-U0 基线可追踪性

在 `flexatten-910b:v1` 容器内运行：

```bash
source /home/miniconda3/Ascend/cann-8.5.0/set_env.sh
cd /tmp
PYTHONPATH=/tmp/flexatten_pydeps:/home/whzhang/pytorch-flexatten/build/packages \
TORCHINDUCTOR_NPU_CATLASS_DIR=/home/whzhang/catlass-flexatten \
python3.11 /home/whzhang/pytorch-flexatten/test_flex_atten_catlass/scripts/run_u0_baseline_verify.py
```

脚本会把固定基线输出写入 `test_flex_atten_catlass/results/`、`test_flex_atten_catlass/reports/` 和 `test_flex_atten_catlass/artifacts/`。

## 单 smoke 测试

`run_catlass_fai_mvp.py` 是阶段 0 验收形态的短 smoke test。

## GPU 参考脚本

在 CUDA 机器上运行：

```bash
python test_flex_atten_catlass/run_gpu_reference_suite.py --output gpu_reference_results.json
```

GPU 脚本会对比 no-mask 和 causal 场景下的 SDPA 与 compiled FlexAttention，并包含 `score_mod` smoke test。

## 一键 CATLASS FAI Smoke

在 `flexatten-910b:v1` 容器内运行：

```bash
/home/whzhang/pytorch-flexatten/test_flex_atten_catlass/run_catlass_fai_mvp_oneclick.sh
```

详细 smoke 测试手册见 `test_flex_atten_catlass/CATLASS_FAI_MVP_TEST_MANUAL.md`。2026-04-29 smoke 运行记录见 `plans/flexattention-catlass-fai-mvp-smoke-record-20260429.md`。

## Smoke 产物与调用链

整理后的生成文件、日志、源码快照和逐阶段调用链分析记录在 `test_flex_atten_catlass/CATLASS_FAI_MVP_CALL_CHAIN_AND_ARTIFACTS.md`。选取的 smoke 产物保存在 `test_flex_atten_catlass/smoke_artifacts_20260430/`，完整清单见 `smoke_artifacts_20260430/MANIFEST.md`。

## FAI-U1 语义可用性

在 `flexatten-910b:v1` 容器内运行：

```bash
source /home/miniconda3/Ascend/cann-8.5.0/set_env.sh
cd /tmp
PYTHONPATH=/tmp/flexatten_pydeps:/home/whzhang/pytorch-flexatten/build/packages \
TORCHINDUCTOR_NPU_CATLASS_DIR=/home/whzhang/catlass-flexatten \
ASCEND_RT_VISIBLE_DEVICES=0 \
python3.11 /home/whzhang/pytorch-flexatten/test_flex_atten_catlass/scripts/run_u1_semantic_correctness.py
```

覆盖范围：

- CATLASS no-mask identity score 与显式 PyTorch reference 对比。
- CATLASS causal identity score 与显式 PyTorch reference 对比。
- CATLASS no-mask `score * 0.5` 与显式 PyTorch reference 对比。
- CATLASS causal `score * 0.5` 与显式 PyTorch reference 对比。
- 对不支持 score graph 和 mask graph 的显式拒绝。
- 生成 wrapper 中 `maskType` 和 `scoreScaleMultiplier` 的后端证据。
