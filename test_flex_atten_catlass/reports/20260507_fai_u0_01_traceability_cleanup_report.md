# FAI-U0 基线可追踪性报告

日期：2026-05-07

## 范围

FAI-U0 的目标是把阶段 0 的 CATLASS FAI MVP 固化成一个可复现、可追踪的基线。本阶段不扩展语义能力，仍然只覆盖固定 MVP 执行形态：fp16、`B=1`、`Hq/Hkv=8/8`、`S=128`、`D=128`、无 mask、identity `score_mod`。

## 代码改动

- 在 `torch_npu/_inductor/kernel/flex_attention_fai.py` 中新增结构化的 `FAIMatchResult`，用于保存匹配结果、失败原因和后续 codegen 参数。
- 保留 `BACKEND="CATLASS"` 和 `BACKEND="CATLASS_FAI"` 作为显式 CATLASS 请求；当 guard 不满足时直接抛出带明确原因的 `RuntimeError`。
- 新增 `TORCHINDUCTOR_NPU_FLEX_ATTENTION_FAI_LOG=1` 诊断输出，让 AUTO fallback 和显式拒绝都能在日志里看到。
- 新增 `test_flex_atten_catlass/scripts/run_u0_baseline_verify.py`，统一产出正确性、guard、性能和后端证据记录。

## 基线验证内容

U0 脚本记录以下内容：

- 正确性：无 mask、标准 contiguous layout，与 PyTorch SDPA 对比。
- 正确性：无 mask、token-major physical layout，与 PyTorch SDPA 对比。
- Guard：`D=64 + BACKEND="CATLASS"` 必须被显式拒绝，并给出原因。
- 性能 smoke：eager SDPA 与 compiled CATLASS 的基础延迟对比。
- 调用链证据：生成 wrapper `.cpp` 路径、Inductor cache 路径，以及 wrapper 是否包含 `FAInferFp16`、`fai_kernel.cpp`、`fai_tiling.cpp`。

## 运行产物

容器内运行后，脚本会写入以下固定位置：

```text
test_flex_atten_catlass/results/20260507_fai_u0_baseline_results.json
test_flex_atten_catlass/results/20260507_fai_u0_baseline_results.md
test_flex_atten_catlass/artifacts/20260507_fai_u0_baseline_verify/
```

运行日志记录在：

```text
test_flex_atten_catlass/logs/20260507_fai_u0_baseline_verify_run001.log
```

## 验收结论

- `BACKEND="CATLASS"` 在阶段 0 支持形态下可以进入 CATLASS FAI。
- `BACKEND="CATLASS"` 在不支持形态下会带明确原因拒绝，而不是静默 fallback。
- 生成的 wrapper 证明执行链路进入了 CATLASS FAI，而不是 Python 侧捷径或原有 Triton 路径。
- 结果、日志、报告和关键生成产物都保存在稳定测试目录中，便于后续阶段对比。
