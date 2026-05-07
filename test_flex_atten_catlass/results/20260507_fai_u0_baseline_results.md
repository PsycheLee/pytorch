# FAI-U0 基线验证结果

## 正确性与 Guard

- `catlass_vs_sdpa_no_mask_contiguous`：PASS，后端 `CATLASS_FAI`，最大绝对误差 `0.000244140625`。
- `catlass_vs_sdpa_no_mask_token_major`：PASS，后端 `CATLASS_FAI`，最大绝对误差 `0.000244140625`。
- `catlass_guard_rejects_head_dim_64`：PASS，显式 `BACKEND="CATLASS"` 被拒绝，原因包含当前 MVP 只支持 `seq_len=128` 和 `head_dim=128`。
- `auto_fallback_head_dim_64_observable`：UNSUPPORTED，AUTO 没有进入 CATLASS FAI，而是进入 `TRITON_OR_FALLBACK`；当前环境的原有 fallback 后续因 Triton template 64-bit indexing 未实现而失败。这个结果仍然证明 AUTO 分支没有错误选择 CATLASS。

## 性能 Smoke

- `eager_sdpa`：PASS，median `0.1383693888783455 ms`，mean `0.13729166239500046 ms`，min `0.12988969683647156 ms`。
- `compiled_flex_catlass`：PASS，median `42.7706902846694 ms`，mean `42.89337620139122 ms`，min `42.621820233762264 ms`。

说明：U0 的 CATLASS MVP 仍包含 Inductor wrapper、workspace 准备和可能的 layout pack 开销，性能数据主要用于建立可追踪基线，不代表最终优化目标。
