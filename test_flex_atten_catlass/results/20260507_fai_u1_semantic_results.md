# FAI-U1 语义可用性验证结果

## 正确性与 Guard

- `no_mask_identity`：PASS，后端 `CATLASS_FAI`，`maskType=0`，`scoreScale=1.0`，最大绝对误差 `0.00048828125`。
- `causal_identity`：PASS，后端 `CATLASS_FAI`，`maskType=2`，`scoreScale=1.0`，最大绝对误差 `0.0009765625`。
- `no_mask_score_half`：PASS，后端 `CATLASS_FAI`，`maskType=0`，`scoreScale=0.5`，最大绝对误差 `0.000244140625`。
- `causal_score_half`：PASS，后端 `CATLASS_FAI`，`maskType=2`，`scoreScale=0.5`，最大绝对误差 `0.001953125`。
- `reject_custom_score_add_one`：PASS，显式拒绝不支持的 `score + 1.0` score graph，错误信息包含 `score_mod` 和 `CATLASS FAI cannot be used`。
- `reject_custom_diagonal_mask`：PASS，显式拒绝不支持的 diagonal mask graph，错误信息包含 `mask_mod` 和 `CATLASS FAI cannot be used`。

## 性能 Smoke

- `eager_sdpa_no_mask`：PASS，median `0.1390203833580017 ms`，mean `0.19044987857341766 ms`，min `0.12855976819992065 ms`。
- `catlass_no_mask_identity`：PASS，median `44.28899008780718 ms`，mean `44.74893398582935 ms`，min `44.026659801602364 ms`。
- `catlass_causal_identity`：PASS，median `44.89495977759361 ms`，mean `48.67181573063135 ms`，min `44.08827982842922 ms`。

说明：U1 的重点是语义正确性和后端可追踪性。当前 CATLASS wrapper 仍有额外 workspace、mask 准备和 layout 处理成本，性能优化留给后续阶段。
