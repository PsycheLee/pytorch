# FAI-U0 Baseline Results

## Correctness / Guard
- catlass_vs_sdpa_no_mask_contiguous: PASS, backend=CATLASS_FAI, max_abs=0.000244140625
- catlass_vs_sdpa_no_mask_token_major: PASS, backend=CATLASS_FAI, max_abs=0.000244140625
- catlass_guard_rejects_head_dim_64: PASS, backend=None, max_abs=None
  message: BackendCompilerFailed('backend=\'inductor\' raised:\nLoweringException: RuntimeError: BACKEND=\'CATLASS\' requested but CATLASS FAI cannot be used: only seq_len=128 and head_dim=128 are supported\n  target: flex_attention\n  args[0]: TensorBox(StorageBox(\n    InputBuffer(name=\'arg0_1\', layout=FixedLayout(\'npu:0\', torch.float16, size=[1, 8, 128, 64], stride=[65536, 8192, 64, 1]))\n  ))\n  args[1]: TensorBox(StorageBox(\n    InputBuffer(name=\'arg1_1\', layout=FixedLayout(\'npu:0\', torch.float16, size=[1, 8, 128, 64], stride=[65536, 8192, 64, 1]))\n  ))\n  args[2]: TensorBox(StorageBox(\n ...
- auto_fallback_head_dim_64_observable: UNSUPPORTED, backend=TRITON_OR_FALLBACK, max_abs=None
  message: BackendCompilerFailed('backend=\'inductor\' raised:\nLoweringException: NotImplementedError: 64-bit indexing is not yet implemented for triton templates\n  target: flex_attention\n  args[0]: TensorBox(StorageBox(\n    InputBuffer(name=\'arg0_1\', layout=FixedLayout(\'npu:0\', torch.float16, size=[1, 8, 128, 64], stride=[65536, 8192, 64, 1]))\n  ))\n  args[1]: TensorBox(StorageBox(\n    InputBuffer(name=\'arg1_1\', layout=FixedLayout(\'npu:0\', torch.float16, size=[1, 8, 128, 64], stride=[65536, 8192, 64, 1]))\n  ))\n  args[2]: TensorBox(StorageBox(\n    InputBuffer(name=\'arg2_1\', layout=Fixe...

## Benchmark
- eager_sdpa: PASS, median_ms=0.1383693888783455, mean_ms=0.13729166239500046, min_ms=0.12988969683647156
- compiled_flex_catlass: PASS, median_ms=42.7706902846694, mean_ms=42.89337620139122, min_ms=42.621820233762264
