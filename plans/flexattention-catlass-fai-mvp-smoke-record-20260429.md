# FlexAttention CATLASS FAI MVP Smoke 实测记录

日期：2026-04-29
容器：`peaceful_lumiere` (`flexatten-910b:v1`)
仓库：`/home/whzhang/pytorch-flexatten`
分支：`feat/flexatten-mvp`
Commit：`822af58d8 Add CATLASS FAI FlexAttention MVP validation`

## 1. 运行命令

```bash
source /home/miniconda3/Ascend/cann-8.5.0/set_env.sh
cd /tmp
ASCEND_RT_VISIBLE_DEVICES=0 \
PYTHONUNBUFFERED=1 \
PYTHONPATH=/tmp/flexatten_pydeps:/home/whzhang/pytorch-flexatten/build/packages \
TORCHINDUCTOR_NPU_CATLASS_DIR=/home/whzhang/catlass-flexatten \
TORCHINDUCTOR_CACHE_DIR=/tmp/flexatten_inductor_cache_smoke_manual_20260429 \
python3.11 /home/whzhang/pytorch-flexatten/test_flex_atten_catlass/run_catlass_fai_mvp.py \
  2>&1 | tee /tmp/flexatten_catlass_smoke_20260429.log
```

## 2. 结果

退出码：`0`

```text
out shape: (1, 8, 128, 128) stride: (131072, 16384, 128, 1)
max_abs_diff: 0.000244140625
CATLASS FAI MVP smoke test passed
```

日志文件：`/tmp/flexatten_catlass_smoke_20260429.log`

Debug trace：

```text
/tmp/torch_compile_debug/run_2026_04_29_15_39_09_103523-pid_125/torchinductor/model__1_inference_3.0
```

## 3. 调用链路

```text
run_catlass_fai_mvp.py
  -> torch.compile(flex_attention, fullgraph=True, dynamic=False)
  -> flex_attention(..., kernel_options={"BACKEND": "CATLASS_FAI"})
  -> torch.ops.higher_order.flex_attention
  -> torch_npu._inductor.kernel.flex_attention.should_use_catlass_fai
  -> torch_npu._inductor.kernel.flex_attention_fai.create_catlass_fai_kernel
  -> CATLASSFAITemplate / async_compile.catlass
  -> generated catlass_fused_5 shared object
  -> catlass_fused_5(..., workspace_0, stream0)
  -> MaybePackBhsdToShd for contiguous [B,H,S,D]
  -> FAInferTiling::GetFATilingParam
  -> FAInferFp16<<<blockDim, nullptr, stream>>>
  -> Triton pointwise layout copy back to contiguous output
  -> torch.testing.assert_close(out, sdpa_ref)
```

## 4. Trace 证据

`output_code.py` 中可以看到：

```text
catlass_fused_5 = async_compile.catlass(...)
catlass_fused_5.catlass_fused_5(... c_void_p(workspace_0.data_ptr()), c_void_p(stream0))
FAInferFp16<<<blockDim, nullptr, stream>>>(...)
```

`ir_post_fusion.txt` 中可以看到：

```text
op11: SchedulerNode(CATLASSTemplateBuffer)
buf11.layout = FixedLayout('npu:0', torch.float16, size=[1, 8, 128, 128], stride=[131072, 128, 1024, 1])
```

## 5. 说明

Python 退出时出现过 `DLLWrapper.__del__` 的 `TypeError: 'NoneType' object is not callable`，这是 Inductor 动态库析构阶段的清理噪声。主测试已经通过并返回退出码 `0`。

## 6. 一键脚本验证

一键脚本也已在同一容器中验证通过：

```bash
LOG_FILE=/tmp/flexatten_catlass_results/catlass_fai_mvp_oneclick_verify_20260429.log \
TORCHINDUCTOR_CACHE_DIR=/tmp/flexatten_inductor_cache_oneclick_verify_20260429 \
/home/whzhang/pytorch-flexatten/test_flex_atten_catlass/run_catlass_fai_mvp_oneclick.sh
```

关键输出：

```text
out shape: (1, 8, 128, 128) stride: (131072, 16384, 128, 1)
max_abs_diff: 0.000244140625
CATLASS FAI MVP smoke test passed
[INFO] CATLASS FAI MVP smoke test finished. Log saved to /tmp/flexatten_catlass_results/catlass_fai_mvp_oneclick_verify_20260429.log
```

## 7. catlass-flexatten 修改确认

本次 FlexAttention 接入 CATLASS FAI MVP 的代码修改只发生在 `pytorch-flexatten` 仓库。`catlass-flexatten` 仓库没有源码修改，实测时只作为外部 CATLASS 源码目录被 `TORCHINDUCTOR_NPU_CATLASS_DIR=/home/whzhang/catlass-flexatten` 引用。

确认命令：

```bash
git -c safe.directory=/home/whzhang/catlass-flexatten \
  -C /home/whzhang/catlass-flexatten status --short
```

确认结果：输出为空，表示工作区干净。

当前 `catlass-flexatten` 状态：

```text
branch: feat/flexatten-mvp
HEAD: 1c8e0b6 Document FlexAttention FAI MVP integration
```

因此本次方案不需要改 CATLASS kernel 本体：MVP 通过 `pytorch-flexatten` 的 Inductor/CATLASS template 生成 wrapper，直接 include 并调用 `catlass-flexatten/examples/23_flash_attention_infer/fai_kernel.cpp` 和 `fai_tiling.cpp`。后续如果要支持 causal mask、GQA/MQA、多 batch、paged KV 或减少 layout pack 开销，优先仍建议在 `pytorch-flexatten` 的 lowering/template 层扩展；只有当 FAI kernel 本身缺少必要 ABI 或 stride/layout 能力时，再修改 `catlass-flexatten`。

## 8. 已提交完整日志文件

本次把完整运行日志作为文件提交到 `pytorch-flexatten/plans/logs/`：

| 日志 | 说明 |
| --- | --- |
| `plans/logs/catlass_fai_mvp_manual_20260429.log` | 手动运行 `run_catlass_fai_mvp.py` 的完整 stdout/stderr |
| `plans/logs/catlass_fai_mvp_oneclick_verify_20260429.log` | 一键脚本验证运行的完整 stdout/stderr |
