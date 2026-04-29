# FlexAttention 接入 CATLASS FAI MVP 实现报告

日期：2026-04-29
仓库：`/home/whzhang/pytorch-flexatten`
分支：`feat/flexatten-mvp`
测试镜像：`flexatten-910b:v1`
容器：`peaceful_lumiere`
CATLASS 源码：`/home/whzhang/catlass-flexatten`

## 1. 实现目标

本次实现的是开发计划中“阶段 0：MVP — 端到端管线跑通”。目标不是做运行时 monkey patch，也不是改共享服务器环境，而是在 `pytorch-flexatten` 源码层面把 PyTorch FlexAttention 的一个最小前向子集接入 CATLASS FlashAttention-Infer example kernel。

端到端链路如下：

```text
用户 torch.compile(flex_attention)
  -> Dynamo / HigherOrder flex_attention 捕获
  -> torch_npu Inductor flex_attention lowering
  -> CATLASS FAI guard 判断
  -> CATLASSFAITemplate 生成 C++/AscendC wrapper
  -> Bisheng 编译 mixed AIC/AIV kernel
  -> runtime workspace 查询、tiling、pack、FAInferFp16 launch
  -> 返回 FlexAttention 输出 Tensor
```

这条链路已经在 `flexatten-910b:v1` 容器内完成源码编译、NPU 正确性测试和性能测试。

## 2. 当前 MVP 支持范围

当前支持的 FlexAttention 子集：

| 项目 | 当前支持 |
| --- | --- |
| 设备 | NPU / Ascend 910B |
| dtype | `torch.float16` |
| batch | `B=1` |
| shape | `[B, H, S, D] = [1, H, 128, 128]` |
| heads | Q/K/V head 数一致，暂不支持 GQA/MQA |
| mask | no-mask，也就是默认 `BlockMask` |
| score_mod | 默认 identity graph |
| scale | 默认 `1/sqrt(head_dim)` |
| layout | 标准 contiguous `[B,H,S,D]` 和 token-major physical layout 均支持 |
| backward | 暂不支持 |

显式调用方式：

```python
out = flex_attention(q, k, v, kernel_options={"BACKEND": "CATLASS_FAI"})
```

AUTO 模式默认会尝试 CATLASS FAI，不能命中 guard 时回落原有 NPU FlexAttention lowering。可用下面的环境变量关闭自动尝试：

```bash
TORCHINDUCTOR_NPU_FLEX_ATTENTION_CATLASS=0
```

显式指定 `BACKEND="CATLASS_FAI"` 时，如果 shape/layout/语义不满足 MVP guard，会抛出带原因的 `RuntimeError`，避免静默回退或产生错误结果。

## 3. Dynamo / HOP 语义边界

用户示例中的 `score_mod` 和 causal `block_mask` 会被 Dynamo 正确捕获：

```python
def causal_mask(b, h, q_idx, kv_idx):
    return q_idx >= kv_idx

def score_mod(score, b, h, q_idx, kv_idx):
    return score * 0.5
```

在 `torch.compile(..., fullgraph=True)` 下，`FlexAttentionHigherOrderVariable` 会把 Python callback 追踪成子 FX graph。causal mask 的核心会表现为 `operator.ge(q_idx, kv_idx)`，`score * 0.5` 会表现为乘常数的 score graph。进入 Inductor 后，整体语义接近：

```text
torch.ops.higher_order.flex_attention(
  q, k, v,
  score_graph,
  block_mask,
  scale,
  kernel_options,
  ...
)
```

本次 MVP 没有把这些通用 FX 子图翻译成 CATLASS FAI 参数。原因是 CATLASS FAI example kernel 本身是固定 online-softmax 管线，不提供通用 `score_mod` callback；causal 虽然可以映射到 FAI `MaskType::CAUSUAL`，但还需要可靠识别 `mask_graph` 等价类，并正确处理 FlexAttention `BlockMask` 元数据到 FAI host 参数/device metadata 的桥接。因此阶段 0 先落 no-mask、identity score、固定 shape 的可验证闭环。

## 4. 主要代码改动

### 4.1 Inductor lowering guard

文件：`torch_npu/_inductor/kernel/flex_attention_fai.py`

新增 `can_use_catlass_fai()` / `should_use_catlass_fai()` / `create_catlass_fai_kernel()`：

| 函数 | 作用 |
| --- | --- |
| `_catlass_fai_sources_available()` | 检查 `examples/23_flash_attention_infer/fai_kernel.cpp` 是否存在 |
| `_is_trivial_score_graph()` | 只接受默认 identity score graph |
| `_is_trivial_mask_graph()` | 只接受默认 no-mask graph |
| `_is_default_scale()` | 只接受默认 `1/sqrt(D)` |
| `can_use_catlass_fai()` | 集中校验 dtype、shape、stride、mask、score、scale、捕获 buffer |
| `should_use_catlass_fai()` | 处理 AUTO/显式 BACKEND 语义 |
| `create_catlass_fai_kernel()` | 创建 token-major 输出 layout 并注册 CATLASS template choice |

layout guard 现在支持两类输入：

```text
standard contiguous inner stride: [S*D, D, 1]
token-major inner stride:        [D, H*D, 1]
```

对 `B=1` 的输入，batch stride 不参与语义判断，因为 batch 维只有一个元素，不同 view 的 batch stride 可以不同但不影响访问正确性。

### 4.2 FlexAttention lowering 接入口

文件：`torch_npu/_inductor/kernel/flex_attention.py`

在原有 flex decoding / Triton template 选择之前增加 CATLASS FAI 分支：

```python
if should_use_catlass_fai(...):
    return create_catlass_fai_kernel(query, key, value)
```

这样 CATLASS FAI 是源码级 Inductor lowering choice，而不是 Python 层拦截或运行时补丁。

### 4.3 CATLASS FAI template

文件：`torch_npu/_inductor/codegen/catlass/fai_template.py`

新增 `CATLASSFAITemplate` 和 `CATLASS_FAI_TEMPLATE`，复用已有 `CATLASSTemplate` / `CATLASSBenchmarkRequest` / mixed kernel 编译链路。

template 生成的 C++ wrapper 负责：

| 步骤 | 说明 |
| --- | --- |
| workspace size query | 计算 seq len、block table、tiling、pack buffer、FAI 临时 buffer 的总 workspace |
| tiling | 调用 `FAInferTiling::GetFATilingParam()` 生成 `FATilingData` |
| metadata copy | 把 q/kv seq len、block table、tiling data 从 host 拷到 device workspace |
| layout pack | `MaybePackBhsdToShd()` 把标准 contiguous `[B,H,S,D]` pack 成 FAI 期望的 `[S,H,D]` physical layout |
| kernel launch | 调用 `FAInferFp16<<<blockDim, nullptr, stream>>>(...)` |

当前 `blockTableHost={0}`，对应单 batch、单 KV block、block size 128 的 MVP 场景。

### 4.4 编译配置

文件：`torch_npu/_inductor/codecache.py`

910B 编译选项补充：

```python
options.extend(["-DCATLASS_ARCH_A2_ENABLED", "-DCATLASS_ARCH=2201"])
```

这会让 CATLASS FAI header 正确选择 AtlasA2/910B 分支。FAI template 也需要 include `catlass/catlass.hpp` 和 `tla/tensor.hpp`，因为基础 CATLASS globals 会生成相关 namespace using。

### 4.5 FlexAttention NPU device validation

文件：`torch_npu/__init__.py`

PyTorch upstream FlexAttention 在 Dynamo 进入 NPU lowering 前会检查设备类型。这里在 torch_npu 初始化时把 FlexAttention 的 `_validate_device` 扩展为允许 `npu`，保留原有 `cuda/cpu` 行为：

```python
if query.device.type not in ("cuda", "cpu", "npu"):
    raise ValueError(...)
```

对应的 NPU lowering 文件也保持同样检查，避免未来入口变化时出现不一致。

### 4.6 Triton helper 兼容

文件：`torch_npu/_inductor/npu_triton_helpers.py`

当前镜像里的 Triton 暴露 `tl.extra.ascend.libdevice`，但没有完整 `tl.extra.cann.extension`。为避免 generated Triton helper import 直接失败，增加 fallback：

```python
extension = getattr(tl.extra.ascend, "extension", None)
libdevice = tl.extra.ascend.libdevice
```

这不是为了让 Triton baseline 一定通过，而是让 import 层面的兼容性更稳。当前 NPU Triton FlexAttention 仍在 lowering 阶段因为 64-bit indexing 限制不可用，测试报告中有明确记录。

## 5. 可扩展性考虑

当前实现虽然范围窄，但避免了“硬 patch 一个脚本”的路线，保留了后续扩展点：

| 后续能力 | 建议接入点 |
| --- | --- |
| causal mask | 在 `flex_attention_fai.py` 中识别 `mask_graph` 的 `q_idx >= kv_idx` 等价类，设置 FAI `maskType=CAUSAL` |
| 常数 score scale | 在 `_is_trivial_score_graph()` 旁新增常数乘法识别，把 `score * c` 折到 FAI scale/tiling 参数 |
| GQA/MQA | 放宽 head guard，正确设置 `numHeads/kvHeads/groupSize` 并补对应测试 |
| 多 batch/变长 | 把 q/kv seq len list、block table 从固定 host array 改成由 FlexAttention metadata 派生 |
| paged KV | 将 FlexAttention block sparse metadata 映射到 FAI block table |
| 输出布局优化 | 逐步消除 host-side D2D pack，或者让 FAI wrapper 支持更多 stride |
| backward | 新增单独 backward lowering，或在不支持时保持明确 guard |

## 6. 已知限制

当前 MVP 的主要限制：

| 限制 | 原因 |
| --- | --- |
| 不支持用户原始 D=64 示例走 CATLASS FAI | 当前阶段固定 `head_dim=128`，D=64 会被 guard 拒绝 |
| 不支持 causal `block_mask` | 尚未实现 `mask_graph` 到 FAI `MaskType` 的安全识别和 metadata 映射 |
| 不支持 `score_mod` | FAI online softmax pipeline 没有通用 callback，需先支持有限模式 |
| CATLASS FAI 当前性能慢于 eager SDPA | MVP wrapper 有 host-side metadata copy 和逐 row D2D pack，目标是正确闭环不是最终性能 |
| LSE 输出是占位 | 当前 forward-only 测试不使用真实 LSE，后续 backward 前必须补齐 |

## 7. 结论

阶段 0 的目标已经达成：FlexAttention 可以通过 `torch.compile` 进入 torch_npu Inductor lowering，并在满足 MVP guard 的情况下生成、编译、调用 CATLASS FAI kernel。实现是源码级 template 集成，具备后续扩展 causal、score_mod、GQA、paged KV 和性能优化的落点。
