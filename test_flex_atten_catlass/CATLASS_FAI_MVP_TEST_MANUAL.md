# CATLASS FAI MVP Smoke 测试手册

本文档说明如何在 `flexatten-910b:v1` 容器内测试 `test_flex_atten_catlass/run_catlass_fai_mvp.py`，并记录 2026-04-29 的一次实测结果和调用链路。

## 1. 测试目标

`run_catlass_fai_mvp.py` 验证 PyTorch FlexAttention 到 CATLASS FAI MVP 的端到端前向链路：

```text
torch.compile(flex_attention)
  -> Dynamo 捕获 higher_order.flex_attention
  -> torch_npu Inductor lowering
  -> should_use_catlass_fai guard 命中
  -> create_catlass_fai_kernel 生成 CATLASSTemplateBuffer
  -> async_compile.catlass 生成 catlass_fused_5 mixed kernel
  -> runtime 调用 catlass_fused_5(..., workspace, stream)
  -> C++ wrapper 做 tiling / metadata copy / layout pack
  -> FAInferFp16<<<blockDim, nullptr, stream>>>
  -> 输出对比 PyTorch SDPA
```

当前 MVP 覆盖范围：`fp16`、`[B,H,S,D]=[1,8,128,128]`、no-mask、identity `score_mod`、默认 scale、前向输出正确性。

## 2. 容器和路径约定

推荐在 `ssh npu` 后使用已经存在的测试容器：

```bash
docker start peaceful_lumiere
docker exec -it peaceful_lumiere bash
```

默认路径：

| 项目 | 默认值 |
| --- | --- |
| 仓库 | `/home/whzhang/pytorch-flexatten` |
| CATLASS 源码 | `/home/whzhang/catlass-flexatten` |
| CANN 环境 | `/home/miniconda3/Ascend/cann-8.5.0/set_env.sh` |
| 临时 Python 依赖 | `/tmp/flexatten_pydeps` |
| Inductor cache | `/tmp/flexatten_inductor_cache_catlass_fai_mvp` |
| 测试日志 | `/tmp/flexatten_catlass_results/*.log` |

## 3. 环境配置

进入容器后执行：

```bash
source /home/miniconda3/Ascend/cann-8.5.0/set_env.sh
cd /home/whzhang/pytorch-flexatten
export ASCEND_RT_VISIBLE_DEVICES=0
export PYTHONPATH=/tmp/flexatten_pydeps:/home/whzhang/pytorch-flexatten/build/packages:${PYTHONPATH:-}
export TORCHINDUCTOR_NPU_CATLASS_DIR=/home/whzhang/catlass-flexatten
export TORCHINDUCTOR_CACHE_DIR=/tmp/flexatten_inductor_cache_catlass_fai_mvp
```

如果容器里没有 `numpy`，只安装到 `/tmp` 临时依赖目录，不修改系统 Python：

```bash
python3.11 -m pip install --target /tmp/flexatten_pydeps numpy
```

## 4. 手动运行 smoke 测试

```bash
cd /tmp
PYTHONUNBUFFERED=1 python3.11 /home/whzhang/pytorch-flexatten/test_flex_atten_catlass/run_catlass_fai_mvp.py \
  2>&1 | tee /tmp/flexatten_catlass_results/catlass_fai_mvp_manual.log
```

通过标准：

```text
out shape: (1, 8, 128, 128) stride: (131072, 16384, 128, 1)
max_abs_diff: 0.000244140625
CATLASS FAI MVP smoke test passed
```

脚本退出码必须为 `0`。

## 5. 一键运行

仓库提供一键脚本：

```bash
/home/whzhang/pytorch-flexatten/test_flex_atten_catlass/run_catlass_fai_mvp_oneclick.sh
```

常用覆盖项：

```bash
ASCEND_RT_VISIBLE_DEVICES=0 \
LOG_FILE=/tmp/flexatten_catlass_results/catlass_fai_mvp_custom.log \
/home/whzhang/pytorch-flexatten/test_flex_atten_catlass/run_catlass_fai_mvp_oneclick.sh
```

如果不希望脚本自动把缺失的 `numpy` 安装到 `/tmp/flexatten_pydeps`：

```bash
INSTALL_MISSING_DEPS=0 /home/whzhang/pytorch-flexatten/test_flex_atten_catlass/run_catlass_fai_mvp_oneclick.sh
```

## 6. 2026-04-29 实测记录

实测命令：

```bash
source /home/miniconda3/Ascend/cann-8.5.0/set_env.sh
cd /tmp
ASCEND_RT_VISIBLE_DEVICES=0 \
PYTHONUNBUFFERED=1 \
PYTHONPATH=/tmp/flexatten_pydeps:/home/whzhang/pytorch-flexatten/build/packages \
TORCHINDUCTOR_NPU_CATLASS_DIR=/home/whzhang/catlass-flexatten \
TORCHINDUCTOR_CACHE_DIR=/tmp/flexatten_inductor_cache_smoke_manual_20260429 \
python3.11 /home/whzhang/pytorch-flexatten/test_flex_atten_catlass/run_catlass_fai_mvp.py \
  2>&1 | tee /tmp/flexatten_catlass_smoke_20260429.log
```

实测结果：PASS。

关键输出：

```text
W0429 15:39:47.674000 125 torch/_inductor/debug.py:454] [0/0] model__1_inference_3 debug trace: /tmp/torch_compile_debug/run_2026_04_29_15_39_09_103523-pid_125/torchinductor/model__1_inference_3.0
out shape: (1, 8, 128, 128) stride: (131072, 16384, 128, 1)
max_abs_diff: 0.000244140625
CATLASS FAI MVP smoke test passed
```

进程退出时出现过如下 Python 清理噪声：

```text
Exception ignored in: <function DLLWrapper.__del__ ...>
TypeError: 'NoneType' object is not callable
```

该信息发生在 Python 退出清理 Inductor 动态库阶段，测试主体已经输出 PASS 且命令退出码为 `0`，不作为失败处理。

## 7. 调用链路核验点

本次 debug trace 目录：

```text
/tmp/torch_compile_debug/run_2026_04_29_15_39_09_103523-pid_125/torchinductor/model__1_inference_3.0
```

可以用下面命令确认确实走到 CATLASS FAI：

```bash
grep -R "catlass_fused_5\|FAInferFp16\|CATLASSTemplateBuffer" -n \
  /tmp/torch_compile_debug/run_2026_04_29_15_39_09_103523-pid_125/torchinductor/model__1_inference_3.0
```

实测 trace 中的关键证据：

| 层级 | 证据 |
| --- | --- |
| Dynamo/HOP | `torch.ops.higher_order.flex_attention(... {BACKEND: CATLASS_FAI, ...})` |
| Inductor IR | `op11: SchedulerNode(CATLASSTemplateBuffer)` |
| generated Python | `catlass_fused_5 = async_compile.catlass(...)` |
| runtime call | `catlass_fused_5.catlass_fused_5(... workspace_0 ..., stream0)` |
| generated C++ | `MaybePackBhsdToShd(...)`、`FAInferTiling::GetFATilingParam(...)` |
| kernel launch | `FAInferFp16<<<blockDim, nullptr, stream>>>(...)` |

相关源码位置：

| 文件 | 作用 |
| --- | --- |
| `test_flex_atten_catlass/run_catlass_fai_mvp.py` | 构造输入、调用 compiled FlexAttention、对比 SDPA |
| `torch_npu/_inductor/kernel/flex_attention.py` | 在 FlexAttention lowering 中选择 CATLASS FAI |
| `torch_npu/_inductor/kernel/flex_attention_fai.py` | MVP guard 和 output layout/template choice |
| `torch_npu/_inductor/codegen/catlass/fai_template.py` | 生成 C++ wrapper、workspace、tiling、pack、FAInferFp16 launch |
| `torch_npu/_inductor/codecache.py` | 910B CATLASS 编译选项和 include 路径 |

## 8. 常见问题

| 现象 | 处理方式 |
| --- | --- |
| `ModuleNotFoundError: numpy` | 运行 `python3.11 -m pip install --target /tmp/flexatten_pydeps numpy`，或直接用一键脚本自动安装到 `/tmp` |
| 找不到 `torch_npu` | 确认 `PYTHONPATH` 包含 `/home/whzhang/pytorch-flexatten/build/packages` |
| 找不到 CATLASS FAI 源码 | 确认 `TORCHINDUCTOR_NPU_CATLASS_DIR=/home/whzhang/catlass-flexatten` |
| 编译 cache 混乱 | 换一个新的 `TORCHINDUCTOR_CACHE_DIR=/tmp/<new-cache-dir>` |
| D=64、causal、score_mod 失败 | 当前 MVP 不支持，这是 guard 的预期行为 |

## 9. 重新构建 torch_npu

如果修改了 C++/Python 源码，需要先在容器内重新构建：

```bash
source /home/miniconda3/Ascend/cann-8.5.0/set_env.sh
cd /home/whzhang/pytorch-flexatten
DISABLE_RPC_FRAMEWORK=TRUE DISABLE_INSTALL_TORCHAIR=TRUE python3.11 setup.py build_ext --inplace
python3.11 setup.py build_py
```
