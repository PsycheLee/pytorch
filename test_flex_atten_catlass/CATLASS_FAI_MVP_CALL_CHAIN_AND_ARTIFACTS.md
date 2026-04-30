# CATLASS FAI MVP Smoke 中间文件与调用链路详解

本文档记录 `run_catlass_fai_mvp.py` smoke test 在 Ascend 910B NPU 容器中的端到端执行链路，以及本次整理出的关键中间文件。核心结论是：Inductor 生成的 `.cpp` 是 CATLASS FAI wrapper，不是完整手写 kernel body；真实 AscendC kernel body 来自 `catlass-flexatten/examples/23_flash_attention_infer/fai_kernel.cpp` 和 `fai_tiling.cpp`，通过 `#include` 被纳入 generated wrapper，然后一起由 Bisheng 编译成 `.so`，最终由 Inductor 生成的 `output_code.py` 加载并调用。

## 1. 本次整理出的中间文件

已整理目录：

```text
test_flex_atten_catlass/smoke_artifacts_20260430/
```

目录内容：

```text
smoke_artifacts_20260430/
├── MANIFEST.md
└── selected/
    ├── generated_catlass/
    │   ├── catlass_fai_benchmark_wrapper.cpp
    │   ├── catlass_fai_benchmark_wrapper.so
    │   ├── catlass_fused_5_wrapper.cpp
    │   └── catlass_fused_5_wrapper.so
    ├── inductor_debug/
    │   ├── fx_graph_readable.py
    │   ├── fx_graph_runnable.py
    │   ├── fx_graph_transformed.py
    │   ├── inductor_provenance_tracking_node_mappings.json
    │   ├── ir_post_fusion.txt
    │   ├── ir_pre_fusion.txt
    │   └── output_code.py
    ├── logs/
    │   ├── manual_smoke.log
    │   └── oneclick_smoke.log
    └── source_refs/
        ├── catlass_fai_kernel.cpp
        └── catlass_fai_tiling.cpp
```

`MANIFEST.md` 记录了三类信息：

- selected 目录中每个文件的 size 和 sha256。
- 原始 Inductor cache `/tmp/flexatten_inductor_cache_smoke_manual_20260429` 的完整文件清单。
- 原始 debug trace `/tmp/torch_compile_debug/run_2026_04_29_15_39_09_103523-pid_125/torchinductor/model__1_inference_3.0` 的完整文件清单。

没有把完整 raw cache 全量提交进仓库，是因为原始 cache 约 450 MB，其中大头是 Bisheng 预编译头 `precompiled.h.gch`。仓库中保留了可审计的关键源码、`.so`、debug trace、日志和完整 manifest，既能复查调用链，又避免把大型临时编译缓存塞进 Git 历史。

## 2. Smoke test 输入阶段

入口文件：

```text
test_flex_atten_catlass/run_catlass_fai_mvp.py
```

该脚本固定 MVP acceptance shape：

```text
B, H, S, D = 1, 8, 128, 128
DEVICE = "npu"
DTYPE = torch.float16
```

核心执行逻辑：

```python
compiled = torch.compile(flex_attention, fullgraph=True, dynamic=False)
out = compiled(q, k, v, kernel_options={"BACKEND": "CATLASS_FAI"})
ref = torch.nn.functional.scaled_dot_product_attention(q, k, v)
torch.testing.assert_close(out, ref, rtol=5e-2, atol=5e-2)
```

关键点是 `kernel_options={"BACKEND": "CATLASS_FAI"}`。这个显式后端开关会让 torch_npu 的 FlexAttention lowering 优先尝试 CATLASS FAI MVP 路径；如果 guard 不满足，应当直接报错，而不是静默 fallback。

本次日志已经整理到：

```text
test_flex_atten_catlass/smoke_artifacts_20260430/selected/logs/manual_smoke.log
test_flex_atten_catlass/smoke_artifacts_20260430/selected/logs/oneclick_smoke.log
```

manual smoke 的核心通过结果：

```text
out shape: (1, 8, 128, 128) stride: (131072, 16384, 128, 1)
max_abs_diff: 0.000244140625
CATLASS FAI MVP smoke test passed
```

## 3. Dynamo / HigherOrderOp 捕获阶段

Python 层调用链：

```text
run_catlass_fai_mvp.py
  -> torch.compile(flex_attention, fullgraph=True, dynamic=False)
  -> compiled(q, k, v, kernel_options={"BACKEND": "CATLASS_FAI"})
  -> torch.ops.higher_order.flex_attention
  -> Dynamo 捕获 FlexAttention HigherOrderOp
  -> 进入 Inductor lowering
```

本次 smoke 是 no-mask、identity score_mod 的 MVP 测试，所以没有复杂的 user-defined score/mask 子图进入 CATLASS FAI。Inductor debug 产物中可以复查捕获后的图：

```text
selected/inductor_debug/fx_graph_readable.py
selected/inductor_debug/fx_graph_runnable.py
selected/inductor_debug/fx_graph_transformed.py
selected/inductor_debug/output_code.py
```

`output_code.py` 中保留了 HigherOrderOp 调用证据：

```text
selected/inductor_debug/output_code.py:239
torch.ops.higher_order.flex_attention(... {BACKEND: CATLASS_FAI, ...})
```

## 4. NPU device validation 阶段

PyTorch FlexAttention 原生实现会校验 Q/K/V device。MVP 修改在：

```text
torch_npu/__init__.py
```

该修改让 FlexAttention validation 接受：

```python
("cuda", "cpu", "npu")
```

作用链路：

```text
FlexAttention Python API
  -> validate query/key/value device
  -> NPU tensor 被允许继续
  -> Dynamo / Inductor 才能捕获后续图
```

如果没有这一层，NPU tensor 会在进入后端 lowering 前被 Python API 拒绝。

## 5. torch_npu FlexAttention lowering 阶段

相关文件：

```text
torch_npu/_inductor/kernel/flex_attention.py
torch_npu/_inductor/kernel/flex_attention_fai.py
```

CATLASS FAI MVP 分支插在原有 NPU FlexAttention lowering 前面。链路如下：

```text
torch_npu._inductor.kernel.flex_attention
  -> should_use_catlass_fai(...)
      -> can_use_catlass_fai(...)
  -> create_catlass_fai_kernel(...)
  -> add_catlass_fai_choice(...)
  -> autotune_select_algorithm("flex_attention_catlass_fai", ...)
```

`can_use_catlass_fai()` 是 MVP guard。当前只放行已经验证过的 phase-0 范围：

```text
1. TORCHINDUCTOR_NPU_CATLASS_DIR 下存在 examples/23_flash_attention_infer/fai_kernel.cpp
2. Q/K/V dtype 均为 torch.float16
3. shape rank 为 4，即 [B, H, S, D]
4. batch size B = 1
5. Q/K/V head 数一致
6. seq_len S = 128
7. head_dim D = 128
8. score_mod 为 identity
9. mask_mod 为 no-mask
10. scale 为默认 1 / sqrt(head_dim)
11. stride 为 contiguous 或 token-major 可处理 layout
```

显式指定后端时的行为：

```text
BACKEND="CATLASS_FAI"
  -> guard 通过：进入 CATLASS FAI MVP
  -> guard 不通过：直接 RuntimeError，避免误以为测试到了 CATLASS FAI

BACKEND="AUTO"
  -> guard 通过：优先进入 CATLASS FAI MVP
  -> guard 不通过：回退原有 NPU lowering
```

Inductor IR 证据在：

```text
selected/inductor_debug/ir_post_fusion.txt:163
op11: SchedulerNode(CATLASSTemplateBuffer)

selected/inductor_debug/ir_post_fusion.txt:171
buf11: CATLASSTemplateBuffer
```

这说明 FlexAttention 已经从普通 NPU lowering 走到了 CATLASS template buffer。

## 6. CATLASS FAI template codegen 阶段

相关文件：

```text
torch_npu/_inductor/codegen/catlass/fai_template.py
```

`fai_template.py` 定义 CATLASS FAI wrapper 模板，并在 render 时把 Inductor 的 Q/K/V/O buffer、shape、stride、kernel signature 填进去，生成 C++ compilation unit。

本次整理出的 generated wrapper：

```text
selected/generated_catlass/catlass_fused_5_wrapper.cpp
selected/generated_catlass/catlass_fai_benchmark_wrapper.cpp
```

其中 `catlass_fused_5_wrapper.cpp` 是 smoke test forward 实际调用的 wrapper；`catlass_fai_benchmark_wrapper.cpp` 来自同一 smoke/验证流程中的 benchmark 入口。

wrapper 的关键结构：

```cpp
#include "fai_kernel.cpp"
#include "fai_tiling.cpp"

extern "C" {
PT_EXPORT int catlass_fused_5(..., size_t* workspace_size, uint8_t* workspace, aclrtStream stream) {
    // workspace size query
    // split workspace
    // prepare qSeq/kvSeq/blockTable/tiling
    // maybe pack B,H,S,D to S,H,D
    // launch FAInferFp16
}
}
```

关键证据：

```text
selected/generated_catlass/catlass_fused_5_wrapper.cpp:66
#include "fai_kernel.cpp"

selected/generated_catlass/catlass_fused_5_wrapper.cpp:130
PT_EXPORT int catlass_fused_5(...)

selected/generated_catlass/catlass_fused_5_wrapper.cpp:199
FAInferTiling::GetFATilingParam(...)

selected/generated_catlass/catlass_fused_5_wrapper.cpp:220
FAInferFp16<<<blockDim, nullptr, stream>>>(...)
```

因此，generated `.cpp` 的职责是 wrapper 和 runtime glue，不是把 AscendC kernel body 重新生成一份。

## 7. 真实 AscendC FAI kernel 来源

真实 kernel 源码来自外部 CATLASS repo：

```text
/home/whzhang/catlass-flexatten/examples/23_flash_attention_infer/fai_kernel.cpp
/home/whzhang/catlass-flexatten/examples/23_flash_attention_infer/fai_tiling.cpp
```

为方便审计，本次已经把这两个源文件快照复制到：

```text
selected/source_refs/catlass_fai_kernel.cpp
selected/source_refs/catlass_fai_tiling.cpp
```

关键证据：

```text
selected/source_refs/catlass_fai_kernel.cpp:35
class FAInferKernel

selected/source_refs/catlass_fai_kernel.cpp:661
extern "C" CATLASS_GLOBAL void FAInferFp16(...)

selected/source_refs/catlass_fai_tiling.cpp:136
int32_t GetFATilingParam(...)
```

编译时的实际 compilation unit 可以理解为：

```text
Inductor generated wrapper .cpp
  + #include "fai_kernel.cpp"
  + #include "fai_tiling.cpp"
  + CATLASS headers
  + CANN / Ascend runtime headers
```

也就是说，`FAInferFp16` 的 kernel body 来自 `catlass-flexatten`，而不是 Inductor 在 cache 中单独新建的完整 kernel 源文件。

## 8. CodeCache 写入与 Bisheng 编译阶段

原始 Inductor cache：
