# FlexAttention CATLASS FAI MVP Tests

`run_catlass_fai_mvp.py` is a smoke test for the source-level Inductor integration.
It requires a built `torch_npu` package and a Python runtime that can import
`torch`, `torch_npu`, and their normal dependencies.

Example command inside the Docker container:

```bash
source /home/miniconda3/Ascend/cann-8.5.0/set_env.sh
cd /tmp
PYTHONPATH=/home/whzhang/pytorch-flexatten/build/packages \
TORCHINDUCTOR_NPU_CATLASS_DIR=/home/whzhang/catlass-flexatten \
python3.11 /home/whzhang/pytorch-flexatten/test_flex_atten_catlass/run_catlass_fai_mvp.py
```

The MVP only covers no-mask fp16 forward with logical shape `[1, H, 128, 128]`
and token-major physical layout. Standard contiguous `[B, H, S, D]`, causal
`BlockMask`, and non-identity `score_mod` should not be expected to take this
path yet.
