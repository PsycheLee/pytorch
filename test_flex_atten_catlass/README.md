# FlexAttention CATLASS FAI MVP Tests

These scripts validate the source-level Inductor -> CATLASS FAI MVP.

## NPU Environment

The expected container is `flexatten-910b:v1`. In the current shared server we
use the running container `peaceful_lumiere` from that image.

The test dependency `numpy` can be installed into a throwaway target directory:

```bash
python3.11 -m pip install --target /tmp/flexatten_pydeps numpy
```

This does not modify the host or the repository.

## NPU Correctness + Performance

```bash
source /home/miniconda3/Ascend/cann-8.5.0/set_env.sh
cd /tmp
PYTHONPATH=/tmp/flexatten_pydeps:/home/whzhang/pytorch-flexatten/build/packages \
TORCHINDUCTOR_NPU_CATLASS_DIR=/home/whzhang/catlass-flexatten \
TORCHINDUCTOR_CACHE_DIR=/tmp/flexatten_inductor_cache \
python3.11 /home/whzhang/pytorch-flexatten/test_flex_atten_catlass/run_npu_flexattention_catlass_suite.py --all
```

Coverage:

- CATLASS_FAI vs PyTorch SDPA, standard contiguous `[1, 8, 128, 128]`
- CATLASS_FAI vs PyTorch SDPA, token-major physical layout
- Triton FlexAttention vs PyTorch SDPA for the same shapes
- guard test for unsupported `head_dim=64`
- median/mean/min latency for eager SDPA, compiled Triton FlexAttention, and compiled CATLASS_FAI

## FAI-U0 Baseline Traceability

Inside the `flexatten-910b:v1` container, run:

```bash
source /home/miniconda3/Ascend/cann-8.5.0/set_env.sh
cd /tmp
PYTHONPATH=/tmp/flexatten_pydeps:/home/whzhang/pytorch-flexatten/build/packages \
TORCHINDUCTOR_NPU_CATLASS_DIR=/home/whzhang/catlass-flexatten \
python3.11 /home/whzhang/pytorch-flexatten/test_flex_atten_catlass/scripts/run_u0_baseline_verify.py
```

The script writes fixed baseline outputs under `test_flex_atten_catlass/results/`,
`test_flex_atten_catlass/reports/`, and `test_flex_atten_catlass/artifacts/`.

## Single Smoke Test

`run_catlass_fai_mvp.py` is a shorter smoke test for the phase-0 acceptance shape.

## GPU Reference

On a CUDA machine:

```bash
python test_flex_atten_catlass/run_gpu_reference_suite.py --output gpu_reference_results.json
```

The GPU script compares SDPA and compiled FlexAttention for no-mask and causal
cases, and includes a smoke test for `score_mod`.

## One-Click CATLASS FAI Smoke

Inside the `flexatten-910b:v1` container, run:

```bash
/home/whzhang/pytorch-flexatten/test_flex_atten_catlass/run_catlass_fai_mvp_oneclick.sh
```

The detailed smoke-test manual is `test_flex_atten_catlass/CATLASS_FAI_MVP_TEST_MANUAL.md`. The 2026-04-29 smoke run record is `plans/flexattention-catlass-fai-mvp-smoke-record-20260429.md`.


## Smoke Artifacts And Call Chain

The curated generated files, logs, source snapshots, and stage-by-stage call-chain analysis are documented in test_flex_atten_catlass/CATLASS_FAI_MVP_CALL_CHAIN_AND_ARTIFACTS.md. The selected smoke artifacts are under test_flex_atten_catlass/smoke_artifacts_20260430/, with a full inventory in smoke_artifacts_20260430/MANIFEST.md.

## FAI-U1 Semantic Usability

Inside the `flexatten-910b:v1` container, run:

```bash
source /home/miniconda3/Ascend/cann-8.5.0/set_env.sh
cd /tmp
PYTHONPATH=/tmp/flexatten_pydeps:/home/whzhang/pytorch-flexatten/build/packages \
TORCHINDUCTOR_NPU_CATLASS_DIR=/home/whzhang/catlass-flexatten \
ASCEND_RT_VISIBLE_DEVICES=0 \
python3.11 /home/whzhang/pytorch-flexatten/test_flex_atten_catlass/scripts/run_u1_semantic_correctness.py
```

Coverage:

- CATLASS no-mask identity score vs explicit PyTorch reference
- CATLASS causal identity score vs explicit PyTorch reference
- CATLASS no-mask `score * 0.5` vs explicit PyTorch reference
- CATLASS causal `score * 0.5` vs explicit PyTorch reference
- explicit rejection for unsupported score and mask graphs
- generated wrapper evidence for `maskType` and `scoreScaleMultiplier`
