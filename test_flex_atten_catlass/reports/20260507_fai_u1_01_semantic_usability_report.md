# FAI-U1 语义可用性报告

日期：2026-05-07

## 范围

FAI-U1 在 U0 的 CATLASS FAI no-mask identity-score smoke 基础上，扩展到一组对 FlexAttention 调用者真正有用的小语义包络：

- 无 mask + identity score。
- causal mask + identity score。
- 无 mask + 常量 score scale，即 `score * 0.5`，同时兼容同类形式 `0.5 * score` 和 `score / c`。
- causal mask + 常量 score scale。

固定 MVP 硬件包络保持不变：fp16、`[B,H,S,D]=[1,8,128,128]`、Q/K/V head 数一致、默认 base scale、输入为 dense contiguous 或 token-major。

## 实现方案

- `torch_npu/_inductor/kernel/flex_attention_fai.py` 新增 score graph 和 mask graph 的语义匹配器。
- causal mask 检测接受 `q_idx >= kv_idx` 的 FX 形式，并在 `FAIMatchResult` 中记录 `FAIMaskType.CAUSAL = 2`。
- 常量 score scale 支持 `score * c`、`c * score` 和 `score / c`，匹配出的乘数保存为 `score_scale_multiplier`。
- lowering 路径把结构化匹配结果传入 `create_catlass_fai_kernel`，codegen 不再复用 U0 的硬编码默认值，而是接收 `mask_type` 和 `score_scale_multiplier`。
- `torch_npu/_inductor/codegen/catlass/fai_template.py` 将 `maskType` 和 `scoreScaleMultiplier` 渲染进生成的 C++ wrapper。
- causal 执行时，wrapper 会在 Inductor workspace 中预留一个 `1024x1024` 的 fp16 上三角 mask，并把 device pointer 传给 `FAInferFp16`；这是因为当前 CATLASS FAI masked epilogue 即使在 causal 语义模式下也会读取 mask tensor。
- `FAInferTiling::GetFATilingParam` 返回后，wrapper 会把 `faTilingData.scaleValue` 乘以 `score_scale_multiplier`，从而保留 CATLASS 默认 `1/sqrt(D)` base scale，再叠加 FlexAttention 的 score_mod 语义。

## 验证结果

验收日志：

```text
test_flex_atten_catlass/logs/20260507_fai_u1_semantic_correctness_run003.log
```

结构化结果：

```text
test_flex_atten_catlass/results/20260507_fai_u1_semantic_results.json
test_flex_atten_catlass/results/20260507_fai_u1_semantic_results.md
```

关键产物：

```text
test_flex_atten_catlass/artifacts/20260507_fai_u1_semantic_usability/
```

验证器会把输出与显式 PyTorch reference 对齐，同时检查生成 wrapper 文本中的 `maskType` 和 `scoreScaleMultiplier`，证明正向用例确实走了 CATLASS FAI，而不是静默 fallback。

最终验收状态：`run003` 通过 4 个正向语义用例、2 个负向 guard 用例和 benchmark smoke。`run001/run002` 是 matcher 调试过程日志，不作为验收日志。
