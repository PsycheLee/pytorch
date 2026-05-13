# FlexAttention CATLASS 子图内联 MVP 方案

## 1. 目标

本方案的目标是把当前 `FlexAttention -> CATLASS FAI` 接入，从“少数 pattern 识别后调用固定 `FAInferFp16` example kernel”，升级为：

```text
FlexAttention API
  -> 捕获 score_mod / mask_mod 子图
  -> 将子图传入 CATLASS attention template
  -> 在 device kernel 内 QK 之后、softmax 之前内联 score_mod / mask_mod
  -> 编译并调用生成的 CATLASS/AscendC attention kernel
```

这个 MVP 优先保证语义闭环，不以极致性能为第一目标。

性能优化、专门 kernel variant、pattern lowering、paged KV、GQA/MQA 等能力放到后续阶段。

## 2. 当前实现的问题

当前实现大致是：

```text
score_mod / mask_mod FX 子图
  -> flex_attention_fai.py pattern match
  -> 识别 identity / scale / no-mask / causal
  -> 生成 mask_type + score_scale_multiplier
  -> fai_template.py 生成 C++ wrapper
  -> wrapper 调用 CATLASS example 的 FAInferFp16
```

它不是子图内联。

当前实现的限制：

- `score_mod` 只支持 identity / 常量 scale。
- `mask_mod` 只支持 no-mask / causal。
- captured tensor 直接不支持，例如 `score + bias[b,h,q,kv]`。
- wrapper 无法修改 `FAInferFp16` 内部的 QK 到 softmax 之间逻辑。
- causal 通过 wrapper 生成 dense mask，而不是 kernel 内直接执行 predicate。

如果目标是任意 `score_mod/mask_mod` 语义，当前黑盒调用 `FAInferFp16` 的方式不够。

## 3. 子图内联的定义

子图内联是指：把用户写的 `score_mod` / `mask_mod` 捕获成 FX/Inductor 子图后，翻译成 CATLASS/AscendC device 代码，并插入 attention kernel 内部。

插入位置必须是：

```text
QK score tile 计算完成
  -> inline score_mod
  -> inline mask_mod
  -> apply -inf for masked score
  -> softmax
  -> PV
```

示例：

```python
def score_mod(score, b, h, q, kv):
    return score + bias[h, q, kv]

def mask_mod(b, h, q, kv):
    return q >= kv
```

目标生成语义类似：

```cpp
float score = qk_score;
score = score + LoadBias(bias, h, q_idx, kv_idx);
bool keep = q_idx >= kv_idx;
score = keep ? score : -INF;
```

## 4. PyTorch 对标路线

看完 PyTorch 当前 FlexAttention 的 Triton 和 Flash/CuteDSL 实现后，可以明确一个原则：

```text
FlexAttention 的核心不是“识别几个 mask pattern”，
而是让 score_mod/mask_mod 子图进入 attention template。
```

PyTorch Triton 路线：

```text
flex_attention.py
  -> build_subgraph_buffer(score_mod)
  -> build_subgraph_buffer(mask_mod)
  -> TritonTemplate(..., subgraphs=[score_graph, mask_graph])
  -> common.py.jinja 在 QK 后调用 modification(subgraph_number=0)
  -> common.py.jinja 在 softmax 前调用 modification(subgraph_number=1)
```

PyTorch Flash/CuteDSL 路线：

```text
flex_attention.py
  -> build score/mask subgraph buffer
  -> CuteDSLTemplate
  -> flash_attention.py.jinja 生成 @cute.jit score_mod(...)
  -> flash_attention.py.jinja 生成 @cute.jit mask_mod(...)
  -> 把 score_mod/mask_mod callback 传给 flash_attn.cute _flash_attn_fwd
```

这说明本 MVP 的正确技术目标是：

```text
实现 CATLASS/AscendC 版 modification(...) 能力
```

而不是：

```text
继续扩 maskType / scoreScaleMultiplier enum
```

对本方案的影响：

- `subgraph_buffer` 和 `mask_graph_buffer` 必须成为 CATLASS inline template 的一等输入。
- template 里必须有明确的 `score_mod` 和 `mask_mod` 插入点。
- captured buffers 必须作为 kernel/template 参数参与 codegen。
- pattern lowering 可以作为后续 fast path，但不能作为主架构。
- 当前新分支不保留旧的 `CATLASS_FAI` wrapper 主线；如果 `FAInferFp16` 无法提供清晰插入点，应改用新写的 reference attention kernel template。

## 5. 和 EVG 的关系

EVG 不作为本方案的核心机制。

EVG 是 CATLASS GEMM 的 epilogue fusion：

```text
C = A @ B
D = epilogue(C)
```

FlexAttention 的 `score_mod/mask_mod` 位于 attention 内部：

```text
score = Q @ K^T
score = score_mod(score, ...)
mask = mask_mod(...)
softmax(score)
out = P @ V
```

因此 EVG 的位置不适合直接实现 FlexAttention 的 `score_mod/mask_mod`。本方案借鉴 PR 28757 的 template/backend 接入方式，而不是复用 EVG 本身。

可借鉴的部分：

- CATLASS template choice。
- `autotune_select_algorithm` 接入。
- `CATLASSBenchmarkRequest`。
- `CATLASSScheduling`。
- `async_compile.catlass` / `CATLASSCodeCache`。

不直接借用的部分：

- GEMM epilogue EVG。

## 6. MVP 范围

为了先完成语义闭环，MVP 限制如下：

```text
forward only
fp16 Q/K/V
B = 1
Hq == Hkv
S = 128
D = 128
static shape
inference only
```

MVP 支持的 `score_mod/mask_mod` 子图 op：

```text
arithmetic:
  add, sub, mul, div

comparison:
  ge, gt, le, lt, eq, ne

logical:
  and, or, not

selection:
  where

constants:
  int, float, bool

captured tensor load:
  先支持 rank 1/2/3/4 contiguous 或简单 stride
```

MVP 暂不追求：

- backward。
- dynamic shape。
- high performance generic inline。
- block skip 优化。
- paged KV。
- GQA/MQA。
- varlen。
- 自动 pattern specialization。

## 7. 总体架构

目标架构：

```text
torch_npu/_inductor/kernel/flex_attention.py
  -> build score_mod subgraph_buffer
  -> build mask_mod mask_graph_buffer
  -> create_catlass_fai_inline_kernel(...)

torch_npu/_inductor/kernel/flex_attention_fai_inline.py
  -> 校验 MVP 支持条件
  -> 创建 AttentionInlinePlan
  -> add_catlass_fai_inline_choice(...)
  -> autotune_select_algorithm(...)

torch_npu/_inductor/codegen/catlass/fai_inline_template.py
  -> 渲染 wrapper
  -> 渲染/包含 inline attention kernel template
  -> 传入 subgraphs

torch_npu/_inductor/codegen/catlass/fai_modification.py
  -> 将 Inductor IR 子图翻译成 CATLASS/AscendC 表达式

torch_npu/_inductor/codegen/catlass/fai_kernel_inline.cpp.jinja
  -> 基于 FAInferFp16 skeleton 或新 reference attention kernel
  -> 在 QK 后、softmax 前插入 generated score/mask code
```

## 8. Kernel carrier 选择

本 MVP 不应该把 `FAInferFp16` 绑定成唯一核心。更准确的说法是：

```text
FAInferFp16 是候选 kernel carrier，不是最终架构本身。
```

需要先做 Phase 0 插入点分析，然后在两个实现路径之间选择：

### 路径 A: fork FAInferFp16

适用条件：

- 能定位到 QK score tile。
- QK 后、softmax 前有可修改的中间表示。
- mask 应用逻辑能被替换或旁路。
- 改造后仍能保持原有 tiling/workspace/launch 基本结构。

优点：

- 复用已有 FAI tiling、online softmax、PV、workspace。
- 更容易和当前 baseline 对齐。

风险：

- example kernel 结构可能不适合插入任意子图。
- 内部可能过度特化，改造成本高于重写 reference kernel。

### 路径 B: 新写 reference inline attention kernel

适用条件：

- `FAInferFp16` 插入点不清晰。
- 改造黑盒 example 会让主线被绑死。
- 第一版更需要语义正确性，而不是性能。

优点：

- 插入点完全可控。
- 更接近 PyTorch Triton template 的结构。
- 后续更容易演进 generic inline 和 pattern specialization。

风险：

- 第一版性能可能更差。
- 需要自己写更多 attention 主流程。

建议：

```text
Phase 0 结束后做技术决策：
  如果 FAInferFp16 插入点清晰 -> 路径 A
  如果不清晰 -> 路径 B
```

无论选哪条路，主架构都必须保持：

```text
subgraph_buffer/mask_graph_buffer
  -> CATLASS/AscendC modification codegen
  -> QK 后、softmax 前 inline
```

## 9. FAInferFp16 的使用方式

在本目标下，`FAInferFp16` 不能再作为黑盒直接调用。

当前方式不可满足子图内联：

```text
wrapper -> FAInferFp16(...)
```

因为 wrapper 无法插入逻辑到 `FAInferFp16` 内部。

新的使用方式：

```text
FAInferFp16 example source
  -> 作为 kernel skeleton / baseline
  -> fork/复制成 inline kernel template
  -> 增加 score_mod / mask_mod 插入点
  -> 生成新的 FAInferFp16Inline kernel
```

可复用：

- Q/K/V tile 搬运。
- QK matmul。
- online softmax 结构。
- PV matmul。
- workspace 组织。
- tiling 结构。
- launch 参数。

必须改造：

- QK 后、softmax 前的 score tile 处理。
- mask 应用位置。
- captured tensor 参数传递和 load。

## 10. 阶段划分

### Phase 0: 基线梳理和插入点定位

目标：明确 `FAInferFp16` 是否适合作为 inline kernel carrier，以及内部哪里可以插入 `score_mod/mask_mod`。

工作：

1. 阅读 `examples/23_flash_attention_infer/fai_kernel.cpp`。
2. 找到 QK score tile 生成位置。
3. 找到当前 mask 应用位置。
4. 找到 softmax 前最后一次 score 可修改位置。
5. 记录 score tile 的数据结构、dtype、shape、索引变量。
6. 写一份插入点分析文档。
7. 做出 carrier 决策：fork `FAInferFp16`，还是新写 reference inline attention kernel。

验收：

- 能明确回答：`score_mod` 应插入在哪一行/哪个函数附近。
- 能明确回答：`mask_mod` 应替换或补充当前哪段 mask 逻辑。
- 能画出 kernel 内部 `QK -> mask -> softmax -> PV` 数据流。
- 能明确选择路径 A 或路径 B，并说明原因。

### Phase 1: 新建 CATLASS_INLINE backend 开关

目标：在干净分支上新增显式 inline backend。旧的 `CATLASS_FAI` wrapper 路径已从本分支移除，如需对照可回原分支查看。

工作：

1. 增加 backend 名称，例如：

   ```text
   CATLASS_INLINE
   CATLASS_FAI_INLINE
   ```

2. 在 `flex_attention.py` lowering 中增加 inline 路径选择。
3. 默认 AUTO 不启用 inline，必须显式指定 backend。
4. unsupported 情况直接报错，不静默 fallback。

验收：

- `BACKEND="CATLASS_FAI_INLINE"` 或 `BACKEND="CATLASS_INLINE"` 可以进入新代码路径。
- 未实现时抛出清晰错误。
- Triton 路径不受影响。

### Phase 2: 保留并传递子图

目标：CATLASS inline template 能拿到完整 `score_mod/mask_mod` 子图。

工作：

1. 修改 lowering：

   ```python
   create_catlass_fai_inline_kernel(
       query,
       key,
       value,
       subgraph_buffer,
       mask_graph_buffer,
       score_mod_other_buffers,
       mask_mod_other_buffers,
       ...
   )
   ```

2. 新建：

   ```text
   torch_npu/_inductor/kernel/flex_attention_fai_inline.py
   ```

3. 定义 `AttentionInlinePlan`：

   ```python
   AttentionInlinePlan(
       dtype,
       batch,
       heads,
       q_len,
       kv_len,
       head_dim,
       layout_kind,
       score_graph,
       mask_graph,
       score_captures,
       mask_captures,
   )
   ```

4. 保留 MVP shape/dtype 校验。

验收：

- inline backend 能拿到 `subgraph_buffer` 和 `mask_graph_buffer`。
- captured buffers 能进入 input_nodes。
- 不再通过 `mask_type/score_scale_multiplier` 表达 score/mask 语义。

### Phase 3: 建立 inline template 框架

目标：建立一个能接收 subgraphs 的 CATLASS FAI inline template。

工作：

1. 新建：

   ```text
   torch_npu/_inductor/codegen/catlass/fai_inline_template.py
   ```

2. 类似 `CATLASSFAITemplate`，但支持：

   ```python
   subgraphs=[score_subgraph, mask_subgraph]
   captured input_nodes
   ```

3. 生成新的 wrapper 名称，例如：

   ```text
   catlass_fai_inline_fp16_s128d128
   ```

4. 接入 `autotune_select_algorithm`。
5. 对齐 PyTorch template 语义，提供 CATLASS/AscendC 版：

   ```python
   modification(subgraph_number=0, ...)
   modification(subgraph_number=1, ...)
   ```

验收：

- 能生成 C++ source。
- 能进入 `async_compile.catlass`。
- source 中包含 inline kernel skeleton。

### Phase 4: fork FAInferFp16 为 inline kernel skeleton

目标：不再黑盒调用 example kernel，而是生成可插 hook 的 kernel。如果 Phase 0 判定 `FAInferFp16` 不适合作为 carrier，则本阶段改为实现 reference inline attention kernel skeleton。

工作：

1. 复制必要文件到 torch_npu 内部目录，例如：

   ```text
   torch_npu/_inductor/codegen/catlass/fai_inline/
     fai_kernel_inline.cpp.jinja
     kernel_common.hpp
     fai_tiling.cpp
   ```

2. 将 `FAInferFp16` 改造为：

   ```cpp
   FAInferFp16Inline
   ```

3. 在 QK 后、softmax 前加入固定 hook：

   ```cpp
   ApplyGeneratedScoreMod(...)
   ApplyGeneratedMaskMod(...)
   ```

4. 第一版 hook 可以先是 identity/no-mask。
5. 如果选择 reference kernel 路径，先实现最小 `QK -> online softmax -> PV` 主循环，再插入 hook。

验收：

- 不内联任何复杂逻辑时，结果等价当前 no-mask identity。
- kernel 名称和 wrapper 调用路径独立于 example `FAInferFp16`。
- 选定 carrier 后，后续 phase 不再依赖原始黑盒 `FAInferFp16`。

### Phase 5: 实现最小 CatlassModificationCodegen

目标：把简单 score/mask 子图翻译成 device 代码。

工作：

1. 新建：

   ```text
   torch_npu/_inductor/codegen/catlass/fai_modification.py
   ```

2. 实现类似 Triton `modification(...)` 的接口：

   ```python
   render_modification(
       subgraph,
       output_name,
       fixed_inputs={
           "score": "...",
           "b": "...",
           "h": "...",
           "m": "...",
           "n": "...",
       },
   )
   ```

3. 支持最小 ops：

   ```text
   add/sub/mul/div
   ge/le/gt/lt/eq/ne
   logical_and/or/not
   where
   constants
   ```

4. 先生成 scalar C++ 表达式，不追求 vector 化。

验收：

- `score * 0.5` 生成 device 表达式。
- `q_idx >= kv_idx` 生成 bool 表达式。
- `where(mask, score, -inf)` 类表达可生成。

### Phase 6: tile 逐元素内联

目标：在 score tile 上逐元素应用 generated score/mask code。

工作：

1. 明确 score tile 的循环维度：

   ```text
   mi in BLOCK_M
   ni in BLOCK_N
   ```

2. 对每个 tile 元素构造：

   ```text
   score
   b
   h
   q_idx
   kv_idx
   ```

3. 生成：

   ```cpp
   score = generated_score_mod(...);
   bool keep = generated_mask_mod(...);
   score = keep ? score : -INF;
   ```

4. 第一版允许性能低，优先正确性。

验收：

- causal mask 通过子图内联实现，不依赖 `maskType=2`。
- score scale 通过子图内联实现，不依赖 `scoreScaleMultiplier`。
- no-mask / causal / scale 与 PyTorch 结果对齐。

### Phase 7: captured tensor load

目标：支持 `bias` / `mask_tensor` 这类 captured tensor。

工作：

1. 让 captured buffers 进入 kernel 参数。
2. 为 captured buffers 传入 shape/stride/ptr。
3. 实现 `load(buffer, index)` codegen。
4. MVP 限制：

   ```text
   rank <= 4
   static shape/stride
   contiguous 或简单 stride
   dtype: fp16/fp32/bool/int32
   ```

5. 支持示例：

   ```python
   score + bias[h, q, kv]
   mask_tensor[q, kv]
   ```

验收：

- additive bias correctness 通过。
- captured bool mask correctness 通过。
- 生成代码中不再需要 dense causal mask wrapper。

### Phase 8: correctness test matrix

目标：建立语义正确性闭环。

测试组合：

1. identity score + no mask。
2. `score * 0.5`。
3. causal mask。
4. sliding window mask。
5. additive bias。
6. captured bool mask。
7. `score + bias` + causal。
8. logical composition：

   ```python
   (q >= kv) & (q - kv < window)
   ```

验收：

- 与 PyTorch/Triton FlexAttention 输出对齐。
- unsupported op 报错清晰。
- captured tensor shape/stride 不支持时错误清晰。

### Phase 9: 文档和调试能力

目标：让生成失败和结果错误可定位。

工作：

1. 增加 dump 开关：

   ```text
   TORCHINDUCTOR_NPU_FLEX_ATTENTION_CATLASS_INLINE_LOG=1
   ```

2. dump 信息：

   ```text
   score graph summary
   mask graph summary
   captured buffers
   generated device code
   kernel source path
   selected backend
   ```

3. 写开发文档：

   ```text
   docs/zh/flexattention_catlass_inline.md
   ```

验收：

- 出错时能定位是 lowering、codegen、compile、runtime 还是 accuracy 问题。

## 11. 后续性能阶段

在语义 MVP 完成后，再进入性能阶段。

### Phase 10: pattern specialization

目标：对高频 pattern 走专门 kernel，而不是 generic inline。

优先 pattern：

```text
no-mask
causal
sliding window
additive bias
ALiBi
prefix
document mask
```

策略：

```text
recognized pattern -> specialized kernel variant
otherwise -> generic inline
```

这和 PyTorch 的方向一致：generic inline 保证表达能力，specialized variant 保证高频场景性能。

### Phase 11: layout 和 workspace 优化

目标：

- 避免 runtime layout pack。
- 支持 token-major fast path。
- 对 contiguous layout 决定 fallback 或 native kernel。
- 减少 host 侧 per-call 分配。

### Phase 12: kernel family

目标：

```text
D=64 / D=128
GQA/MQA
varlen
paged KV
decode / prefill
bf16
```

## 12. 路线正确性判断

看完 PyTorch Triton/Flash 后，本方案路线需要坚持以下判断：

```text
正确：
  template backend + subgraph inline + generated kernel

可作为历史 baseline 对照：
  原分支里的 pattern match + existing FAI example wrapper

错误主线：
  继续扩 maskType，让 wrapper 喂 dense mask 给黑盒 FAInferFp16
```

后续性能是可以继续调优的，因为 inline template 架构天然允许：

- generic inline fallback。
- trivial mod 消除。
- causal/window/ALiBi/additive bias 等 pattern specialization。
- tile/block/autotune choices。
- layout fast path。
- captured tensor load 优化。
- 未来接入更高性能 kernel family。

如果第一版只是为了省事继续调用黑盒 `FAInferFp16`，后续性能和功能都会被黑盒接口限制；如果第一版建立了 `modification(...)` codegen，哪怕慢，也是在正确抽象上变快。

## 13. 风险

### 13.1 插入点复杂

`FAInferFp16` example 可能没有清晰的 score tile 插入点，或者 score 在多个 epilogue/block 里被处理。

应对：

- Phase 0 必须先完成插入点分析。
- 如果 example kernel 不适合改造，需要新写一个更简单的 reference attention kernel template。

### 13.2 子图 codegen 工作量大

CATLASS/AscendC 没有 Triton 那样现成的 `tl.load/tl.where` 表达系统。

应对：

- MVP 先支持小 op 集。
- 先 scalar 逐元素实现。
- 后续再向 vector/tile codegen 演进。

### 13.3 captured tensor load 容易错

索引、stride、broadcast、dtype 都容易出错。

应对：

- MVP 限制 rank 和 layout。
- 每种 captured buffer 增加独立 correctness test。

### 13.4 性能可能较差

generic inline 可能导致更多分支、更多 load、更多寄存器/UB 压力。

应对：

- 这个阶段接受性能一般。
- 后续用 pattern specialization 优化高频场景。

## 14. 里程碑

### Milestone A: Inline backend skeleton

交付：

- `BACKEND=CATLASS_FAI_INLINE` 可进入新路径。
- 能生成并编译 identity/no-mask kernel。
- 不再黑盒调用原始 `FAInferFp16`。

### Milestone B: score/mask scalar inline

交付：

- `score * const` 通过子图内联实现。
- causal mask 通过子图内联实现。
- 结果与 PyTorch/Triton 对齐。

### Milestone C: captured tensor inline

交付：

- additive bias 通过。
- captured bool mask 通过。
- generated source 可 dump。

### Milestone D: MVP 完成

交付：

- 支持 MVP op 集。
- correctness test matrix 通过。
- unsupported op 有清晰错误。
- 文档说明完整。

## 15. 最终判断

如果目标是先实现真正 FlexAttention 语义，那么正确路线是：

```text
实现 CATLASS/AscendC 版 modification(...)
```

当前 `FAInferFp16` example 仍然有价值，但它只能作为 attention kernel skeleton。它不能继续作为黑盒 kernel 使用。

本方案的 MVP 成功标准不是性能最优，而是：

```text
score_mod/mask_mod 子图能够进入 CATLASS template，
并在 QK 后、softmax 前生成 device 代码完成语义。
```
