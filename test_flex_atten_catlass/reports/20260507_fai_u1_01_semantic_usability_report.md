# FAI-U1 Semantic Usability Report

Date: 2026-05-07

## Scope

FAI-U1 expands the U0 CATLASS FAI path from one no-mask identity-score smoke case to a small semantic envelope that is useful for FlexAttention callers:

- no-mask + identity score
- causal mask + identity score
- no-mask + constant score scale (`score * 0.5`, same lowering class as `0.5 * score` and `score / c`)
- causal mask + constant score scale

The fixed MVP hardware envelope remains unchanged: fp16, `[B,H,S,D]=[1,8,128,128]`, equal Q/K/V heads, default base scale, and dense contiguous or token-major inputs.

## Implementation

- `torch_npu/_inductor/kernel/flex_attention_fai.py` now has semantic graph matchers for score and mask subgraphs.
- Causal mask detection accepts the FX form of `q_idx >= kv_idx` and records `FAIMaskType.CAUSAL = 2` in `FAIMatchResult`.
- Constant score scaling accepts `score * c`, `c * score`, and `score / c`; the multiplier is stored as `score_scale_multiplier`.
- The lowering path now passes the structured match result into `create_catlass_fai_kernel`, so codegen receives `mask_type` and `score_scale_multiplier` instead of reusing U0 hard-coded defaults.
- `torch_npu/_inductor/codegen/catlass/fai_template.py` renders `maskType` and `scoreScaleMultiplier` into the generated C++ wrapper.
- For causal execution, the wrapper reserves a 1024x1024 fp16 upper-triangular mask in Inductor workspace and passes that device pointer to `FAInferFp16`; this is required because the current CATLASS FAI masked epilogue reads a mask tensor even when the semantic mode is causal.
- After `FAInferTiling::GetFATilingParam`, the wrapper multiplies `faTilingData.scaleValue` by the score multiplier, preserving CATLASS' default `1/sqrt(D)` base scale.

## Verification

Run log:

```text
test_flex_atten_catlass/logs/20260507_fai_u1_semantic_correctness_run003.log
```

Structured results:

```text
test_flex_atten_catlass/results/20260507_fai_u1_semantic_results.json
test_flex_atten_catlass/results/20260507_fai_u1_semantic_results.md
```

Artifacts:

```text
test_flex_atten_catlass/artifacts/20260507_fai_u1_semantic_usability/
```

The verifier checks numerical correctness against an explicit PyTorch reference and checks generated wrapper text for the expected `maskType` and `scoreScaleMultiplier`, proving the positive cases use CATLASS FAI rather than silently falling back.

Final run status: run003 passed all four positive semantic cases, both negative guard cases, and the benchmark smoke. run001/run002 were matcher-debug attempts and are not the acceptance log.
