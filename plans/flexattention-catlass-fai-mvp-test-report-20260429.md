# FlexAttention 接入 CATLASS FAI MVP 测试报告

日期：2026-04-29
仓库：`/home/whzhang/pytorch-flexatten`
分支：`feat/flexatten-mvp`
测试镜像：`flexatten-910b:v1`
容器：`peaceful_lumiere`
NPU 可见设备：`ASCEND_RT_VISIBLE_DEVICES=0`

## 1. 测试目标

本次测试覆盖阶段 0 MVP 的完整链路：

| 测试类型 | 覆盖内容 |
| --- | --- |
| 构建测试 | 源码编译 `setup.py build_ext --inplace`，Python-only 更新 `setup.py build_py` |
| smoke test | 单一 acceptance shape 编译并执行 CATLASS FAI |
| 正确性测试 | CATLASS FAI 输出对比 PyTorch SDPA |
| layout 测试 | 标准 contiguous 和 token-major physical layout |
| guard 测试 | 不支持的 `head_dim=64` 必须显式拒绝 |
| NPU Triton baseline | 显式 `BACKEND=TRITON` 尝试并记录当前不可用原因 |
| 性能测试 | eager SDPA、compiled Flex TRITON、compiled Flex CATLASS_FAI |
| GPU 对比脚本 | 提供 CUDA 机器上可运行的 SDPA/FlexAttention 参考脚本 |

## 2. 测试环境

容器内基础信息：

| 项目 | 值 |
| --- | --- |
| Python | `python3.11` |
| torch | `2.7.1+cpu` |
| torch_npu | `/home/whzhang/pytorch-flexatten/build/packages/torch_npu/__init__.py` |
| device_count | `1` |
| CATLASS dir | `/home/whzhang/catlass-flexatten` |
| CANN env | `/home/miniconda3/Ascend/cann-8.5.0/set_env.sh` |

为了不修改共享服务器环境，测试依赖 `numpy` 安装在容器内临时目录：

```bash
python3.11 -m pip install --target /tmp/flexatten_pydeps numpy
```

运行时通过 `PYTHONPATH=/tmp/flexatten_pydeps:/home/whzhang/pytorch-flexatten/build/packages` 使用，不改宿主机、不改系统 Python site-packages。

## 3. 构建命令

完整 C++/Python 扩展构建命令：

```bash
source /home/miniconda3/Ascend/cann-8.5.0/set_env.sh
cd /home/whzhang/pytorch-flexatten
DISABLE_RPC_FRAMEWORK=TRUE DISABLE_INSTALL_TORCHAIR=TRUE python3.11 setup.py build_ext --inplace
```

后续 Python-only 代码和脚本更新后，用下面命令刷新 `build/packages`：

```bash
source /home/miniconda3/Ascend/cann-8.5.0/set_env.sh
cd /home/whzhang/pytorch-flexatten
python3.11 setup.py build_py
```

构建结果：通过。

## 4. Smoke test

脚本：`test_flex_atten_catlass/run_catlass_fai_mvp.py`

运行命令：

```bash
source /home/miniconda3/Ascend/cann-8.5.0/set_env.sh
cd /tmp
ASCEND_RT_VISIBLE_DEVICES=0 \
PYTHONPATH=/tmp/flexatten_pydeps:/home/whzhang/pytorch-flexatten/build/packages \
TORCHINDUCTOR_NPU_CATLASS_DIR=/home/whzhang/catlass-flexatten \
TORCHINDUCTOR_CACHE_DIR=/tmp/flexatten_inductor_cache_smoke \
python3.11 /home/whzhang/pytorch-flexatten/test_flex_atten_catlass/run_catlass_fai_mvp.py
```

结果：通过。

关键输出：

```text
out shape: (1, 8, 128, 128) stride: (131072, 16384, 128, 1)
max_abs_diff: 0.000244140625
CATLASS FAI MVP smoke test passed
```

## 5. NPU 正确性和性能套件

脚本：`test_flex_atten_catlass/run_npu_flexattention_catlass_suite.py`

运行命令：

```bash
source /home/miniconda3/Ascend/cann-8.5.0/set_env.sh
cd /tmp
ASCEND_RT_VISIBLE_DEVICES=0 \
PYTHONUNBUFFERED=1 \
PYTHONPATH=/tmp/flexatten_pydeps:/home/whzhang/pytorch-flexatten/build/packages \
TORCHINDUCTOR_NPU_CATLASS_DIR=/home/whzhang/catlass-flexatten \
TORCHINDUCTOR_CACHE_DIR=/tmp/flexatten_inductor_cache_suite4 \
python3.11 /home/whzhang/pytorch-flexatten/test_flex_atten_catlass/run_npu_flexattention_catlass_suite.py \
  --all --warmup 3 --repeat 10 --output-dir /tmp/flexatten_catlass_results
```

结果文件：

```text
/tmp/flexatten_catlass_results/npu_results.json
/tmp/flexatten_catlass_results/npu_results.md
```

脚本退出码：`0`。

Python shutdown 阶段出现过 `DLLWrapper.__del__` 的 `TypeError: 'NoneType' object is not callable`，发生在进程退出清理已加载 Inductor .so 时；主测试已经完成且退出码为 0，当前作为测试噪声记录，不影响正确性结论。

## 6. 正确性结果

容忍阈值：`atol=5e-2`，`rtol=5e-2`。

| Case | Status | max_abs_diff | mean_abs_diff | 说明 |
| --- | --- | ---: | ---: | --- |
| `catlass_fai_vs_sdpa_contiguous` | PASS | `0.000244140625` | `0.0` | 标准 contiguous `[1,8,128,128]` 对比 PyTorch SDPA |
| `triton_vs_sdpa_contiguous` | UNSUPPORTED | N/A | N/A | 当前 NPU Triton FlexAttention lowering 不支持 64-bit indexing |
| `catlass_fai_vs_sdpa_token_major` | PASS | `0.000244140625` | `5.960464477539063e-08` | token-major physical layout 对比 PyTorch SDPA |
| `triton_vs_sdpa_token_major` | UNSUPPORTED | N/A | N/A | 当前 NPU Triton FlexAttention lowering 不支持 64-bit indexing |
| `catlass_guard_rejects_head_dim_64` | PASS | N/A | N/A | 显式 `BACKEND=CATLASS_FAI` 对不支持 shape 正确抛错 |

NPU Triton baseline 的核心错误：

```text
LoweringException: NotImplementedError: 64-bit indexing is not yet implemented for triton templates
target: flex_attention
```

因此本次不能给出 NPU Triton FlexAttention 的精度/性能数值；报告中标记为 `UNSUPPORTED`，不是跳过或忽略。

## 7. 性能结果

测试 shape：`[B,H,S,D] = [1,8,128,128]`，dtype `fp16`，layout contiguous，warmup `3`，repeat `10`。

| Backend | Status | median_ms | mean_ms | min_ms | 说明 |
| --- | --- | ---: | ---: | ---: | --- |
| eager SDPA | PASS | `0.13859989121556282` | `0.13977186754345894` | `0.13369042426347733` | PyTorch 直接实现 baseline |
| compiled Flex TRITON | UNSUPPORTED | N/A | N/A | N/A | 当前 NPU Triton lowering 因 64-bit indexing 限制不可用 |
| compiled Flex CATLASS_FAI | PASS | `44.04835496097803` | `44.08909184858203` | `43.448119424283504` | 阶段 0 MVP 完整链路 |

性能解读：当前 CATLASS FAI MVP 明显慢于 eager SDPA，这是预期的阶段 0 状态。主要开销来自 wrapper 里的 host metadata copy、tiling 数据构造、以及 contiguous 输入到 FAI `[S,H,D]` physical layout 的逐 row device-to-device pack。阶段 0 验收重点是源码级端到端正确闭环，后续性能优化应优先消除 pack 和固定 host metadata copy。

## 8. GPU 对比脚本

脚本：`test_flex_atten_catlass/run_gpu_reference_suite.py`

在 CUDA 机器上运行：

```bash
python test_flex_atten_catlass/run_gpu_reference_suite.py --output gpu_reference_results.json
```

覆盖内容：

| Case | 说明 |
| --- | --- |
| `compiled_flex_vs_sdpa_no_mask` | CUDA compiled FlexAttention no-mask 对比 PyTorch SDPA |
| `compiled_flex_vs_sdpa_causal` | CUDA compiled FlexAttention causal block mask 对比 PyTorch causal SDPA |
| `compiled_flex_score_mod_smoke` | CUDA compiled FlexAttention `score_mod(score * 0.5)` smoke test |
| `sdpa_no_mask` | CUDA SDPA 性能 baseline |
| `compiled_flex_no_mask` | CUDA compiled FlexAttention no-mask 性能 |
| `compiled_flex_causal` | CUDA compiled FlexAttention causal 性能 |

本容器没有 CUDA GPU，因此 GPU 脚本只提供可复现实验代码，没有在当前 NPU 容器中运行。

## 9. 验收结论

阶段 0 MVP 验收通过：

| 验收项 | 结论 |
| --- | --- |
| 源码级实现，不改共享环境 | PASS |
| `torch.compile` 进入 CATLASS FAI lowering | PASS |
| CATLASS FAI kernel 编译和 launch | PASS |
| 对比 PyTorch SDPA 正确性 | PASS |
| contiguous 和 token-major layout | PASS |
| unsupported shape guard | PASS |
| 性能测试输出 | PASS |
| NPU Triton 对比结论 | UNSUPPORTED，原因已确认并记录 |
| GPU 对比脚本 | PASS，已提供 |

下一阶段建议：先做 causal mask 识别和常数 score scale，再减少 runtime pack/copy 开销；等 no-mask 路径性能合理后，再扩展 GQA/MQA、多 batch、paged KV 和 backward。
