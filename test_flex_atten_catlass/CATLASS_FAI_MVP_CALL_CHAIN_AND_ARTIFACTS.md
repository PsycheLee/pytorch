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

```text
/tmp/flexatten_inductor_cache_smoke_manual_20260429
```

这一路径由 smoke 运行时的 `TORCHINDUCTOR_CACHE_DIR` 指定。Inductor/CATLASS 代码生成后，`CATLASSCodeCache.write()` 会把渲染后的 C++ source 写入该 cache，再由 `CATLASSCodeCache.compile()` 调 Bisheng 编译出同 basename 的 `.so`。

本次整理到仓库中的关键 cache 快照：

```text
selected/generated_catlass/catlass_fused_5_wrapper.cpp
selected/generated_catlass/catlass_fused_5_wrapper.so
selected/generated_catlass/catlass_fai_benchmark_wrapper.cpp
selected/generated_catlass/catlass_fai_benchmark_wrapper.so
```

原始 cache 中对应路径可以在 `MANIFEST.md` 里复查，核心文件是：

```text
/tmp/flexatten_inductor_cache_smoke_manual_20260429/ue/cuedi24ddngu5xskh6lk4tmihxl3mhgsiqqmwfqggi27kodfpei5.cpp
/tmp/flexatten_inductor_cache_smoke_manual_20260429/ue/cuedi24ddngu5xskh6lk4tmihxl3mhgsiqqmwfqggi27kodfpei5.so
/tmp/flexatten_inductor_cache_smoke_manual_20260429/pd/cpdivrd43amvoprtec65gro4vtt5eghpd7wtfdea36qs6dpji6ie.cpp
/tmp/flexatten_inductor_cache_smoke_manual_20260429/pd/cpdivrd43amvoprtec65gro4vtt5eghpd7wtfdea36qs6dpji6ie.so
```

相关实现入口：

```text
torch_npu/_inductor/codecache.py
```

关键函数和行号：

```text
torch_npu/_inductor/codecache.py:260
catlass_compile_command(...)

torch_npu/_inductor/codecache.py:303
class CATLASSCodeCache

torch_npu/_inductor/codecache.py:327
CATLASSCodeCache.compile(...)
```

CodeCache 的实际流程：

```text
CATLASSFAITemplate.render()
  -> 生成一整段 C++ wrapper source string
  -> CATLASSCodeCache.write(source_code, "so", ...)
      -> 将 source_code 按 hash 写成 cache 内的 .cpp
      -> hash extra 包含 catlass_compile_command(...)，避免不同编译命令复用同一个 cache key
  -> CATLASSCodeCache.compile(...)
      -> 如果 .so 不存在，构造 Bisheng 命令
      -> subprocess.check_output(cmd_parts, env=os.environ)
      -> 生成 .so
  -> CATLASSCodeCache.load(...)
      -> 加载 .so，暴露导出符号给 Python runtime
```

`catlass_compile_command()` 会组合几类参数：

```text
1. Bisheng compiler 本体
   ASCEND_HOME_PATH 存在时使用：$ASCEND_HOME_PATH/tools/ccec_compiler/bin/bisheng
   否则 fallback 到 PATH 中的 bisheng

2. Bisheng device/compiler options
   例如 --cce-aicore-arch=dav-c220、-O2、-std=c++17、-xcce

3. CATLASS/CANN include path
   包括 catlass/include 和 catlass/examples/23_flash_attention_infer

4. Ascend runtime/link options
   例如 -lruntime、-lascendcl、-ltiling_api、-lplatform

5. 输出类型
   dst_file_ext == "so" 时追加 -shared
```

最终可以把编译单元理解成：

```text
Bisheng input:
  generated wrapper .cpp
    -> #include "fai_kernel.cpp"
    -> #include "fai_tiling.cpp"
    -> include CATLASS headers
    -> include CANN/Ascend runtime headers

Bisheng output:
  generated wrapper .so
    -> 导出 catlass_fused_5 / catlass_fai
    -> 内含 FAInferFp16 kernel body
    -> 内含 host-side wrapper runtime glue
```

本次没有把完整 raw cache 全量提交进 Git，是因为原始 cache 约 450 MB，其中主要体积来自 Bisheng 预编译头 `precompiled.h.gch`。仓库里提交的是足够复查链路的 selected 快照：generated `.cpp/.so`、Inductor debug、日志、真实 CATLASS source refs 和完整 manifest。

## 9. Inductor Python runtime 加载与调用阶段

Inductor 生成的 Python runtime 快照：

```text
selected/inductor_debug/output_code.py
```

关键证据：

```text
selected/inductor_debug/output_code.py:240
catlass_fused_5 = async_compile.catlass(r'''

selected/inductor_debug/output_code.py:588
catlass_fused_5.catlass_fused_5(..., c_void_p(workspace_0.data_ptr()), c_void_p(stream0))
```

`output_code.py` 中的执行流程可以分成两部分。第一部分是编译/加载阶段：

```text
async_compile.catlass(r''' ... generated C++ source ... ''')
  -> 调 torch_npu 的 CATLASS compile/load 逻辑
  -> 写 cache .cpp
  -> Bisheng 编译 .so
  -> dlopen/load .so
  -> 返回 Python 侧 wrapper object：catlass_fused_5
```

第二部分是 forward runtime 阶段：

```text
1. 准备默认 mask metadata 相关小 tensor
2. 运行若干 Triton pointwise glue kernel 生成 dense_mask/default metadata
3. 分配 CATLASS output buffer：buf11
   shape = (1, 8, 128, 128)
   stride = (131072, 128, 1024, 1)
4. 分配 CATLASS workspace：workspace_0
   shape = (110887232,)
   dtype = torch.uint8
5. 获取当前 NPU stream：stream0 = get_raw_stream(0)
6. 调用 .so 中导出的 catlass_fused_5(...)
7. 删除 workspace 和输入临时引用
8. 分配最终 contiguous output：buf13
   stride = (131072, 16384, 128, 1)
9. 运行 triton_poi_fused_6，把 token-major buf11 copy/重排到 buf13
10. 返回 buf13 给 Python smoke test
```

对应 `output_code.py` 片段：

```text
buf11 = empty_strided((1, 8, 128, 128), (131072, 128, 1024, 1), device='npu', dtype=torch.float16)
workspace_0 = empty_strided((110887232, ), (1, ), device='npu', dtype=torch.uint8)
stream0 = get_raw_stream(0)
catlass_fused_5.catlass_fused_5(..., c_void_p(buf11.data_ptr()), 128, 128, 128, None, c_void_p(workspace_0.data_ptr()), c_void_p(stream0))
buf13 = empty_strided((1, 8, 128, 128), (131072, 16384, 128, 1), device='npu', dtype=torch.float16)
triton_poi_fused_6.run(buf11, buf13, 8, 128, 128, stream=stream0)
return (buf13, )
```

这里要特别区分：`output_code.py` 中的 Triton pointwise kernel 不是 CATLASS FAI kernel body。它们只是 Inductor 生成的 glue，用于默认 mask metadata、layout copy 等辅助工作；真正的 FAI kernel launch 发生在 `.so` 内部的 `catlass_fused_5` wrapper 中。

## 10. C++ wrapper runtime 阶段

进入 generated `.so` 后，执行的是 `fai_template.py` 生成的 C++ wrapper。实际 forward 调用的导出函数位于：

```text
selected/generated_catlass/catlass_fused_5_wrapper.cpp:130
PT_EXPORT int catlass_fused_5(...)
```

wrapper 内部关键 helper：

```text
selected/generated_catlass/catlass_fused_5_wrapper.cpp:76
ReserveWorkspace(...)

selected/generated_catlass/catlass_fused_5_wrapper.cpp:83
MaybePackBhsdToShd(...)

selected/generated_catlass/catlass_fused_5_wrapper.cpp:110
GetFaiMvpWorkspaceSize(...)
```

runtime 阶段按顺序做这些事：

```text
1. 读取 MVP 固定参数
   batch = 1
   numHeads = 8
   kvHeads = 8
   seqLen = 128
   headDim = 128
   blockSize = 128

2. 获取 blockDim
   通过 aclrtGetDevice / aclrtGetDeviceProperties 读取 aicoreNum
   blockDim 使用当前设备 AIC core 数

3. workspace size query
   如果 workspace_size 非空，只计算并写回 GetFaiMvpWorkspaceSize(...)
   然后直接 return 0

4. 正式运行时校验 workspace
   workspace == nullptr 时返回错误，避免无 workspace 执行

5. 解析 device pointer
   X -> deviceQ
   W -> deviceK
   Bias -> deviceV
   Y -> deviceO

6. 从 workspace 切 metadata 区
   qSeqDevice
   kvSeqDevice
   blockTableDevice
   tilingDevice

7. 从 workspace 切 packed Q/K/V 区
   qPackedDevice
   kPackedDevice
   vPackedDevice

8. 从 workspace 切 FAI 临时 buffer
   sDevice
   pDevice
   oTempDevice
   oUpdateDevice

9. 在 host 构造 metadata
   qSeqHost = 128
   kvSeqHost = 128
   blockTableHost = 0

10. 调 FAInferTiling::GetFATilingParam(...)
    生成 FATilingData

11. aclrtMemcpy metadata/tiling 到 device
    qSeqHost -> qSeqDevice
    kvSeqHost -> kvSeqDevice
    blockTableHost -> blockTableDevice
    faTilingData -> tilingDevice

12. MaybePackBhsdToShd(...)
    如果输入 layout 已经是 FAI 友好的 token-major，则直接复用原 pointer
    如果是标准 contiguous [B,H,S,D]，则 pack 到 workspace 中的 qPacked/kPacked/vPacked

13. rtGetC2cCtrlAddr(...)
    获取 fftsAddr

14. launch FAInferFp16<<<blockDim, nullptr, stream>>>(...)
```

workspace 切分证据：

```text
catlass_fused_5_wrapper.cpp:160-163
qSeqDevice / kvSeqDevice / blockTableDevice / tilingDevice

catlass_fused_5_wrapper.cpp:168-170
qPackedDevice / kPackedDevice / vPackedDevice

catlass_fused_5_wrapper.cpp:177-180
sDevice / pDevice / oTempDevice / oUpdateDevice
```

layout pack 规则：

```text
如果输入已经是 token-major physical layout：
  strideH == headDim
  strideS == numHeads * headDim
  -> MaybePackBhsdToShd 直接返回原始 device pointer

如果输入是标准 contiguous [B,H,S,D]：
  strideH == S * D
  strideS == D
  -> wrapper 内执行 device-to-device copy
  -> pack 成 FAI 需要的 [S,H,D] physical layout
```

当前 smoke 的 Q/K/V 是标准 contiguous `[1, 8, 128, 128]`，因此 wrapper 内 pack 是实际链路的一部分。它保证了 correctness，但也引入额外 D2D copy，是当前 MVP 性能不理想的重要来源之一。

## 11. 真实 AscendC kernel launch 阶段

最终 launch 位置：

```text
selected/generated_catlass/catlass_fused_5_wrapper.cpp:220
FAInferFp16<<<blockDim, nullptr, stream>>>(...)
```

launch 参数结构：

```cpp
FAInferFp16<<<blockDim, nullptr, stream>>>(
    fftsAddr,
    faiQ,
    faiK,
    faiV,
    nullptr,
    blockTableDevice,
    deviceO,
    qSeqDevice,
    kvSeqDevice,
    sDevice,
    pDevice,
    oTempDevice,
    oUpdateDevice,
    tilingDevice
);
```

`FAInferFp16` 的定义来自 source snapshot：

```text
selected/source_refs/catlass_fai_kernel.cpp:661
extern "C" CATLASS_GLOBAL void FAInferFp16(...)
```

也就是原始 CATLASS 文件：

```text
/home/whzhang/catlass-flexatten/examples/23_flash_attention_infer/fai_kernel.cpp
```

这一步才是真正的 AscendC FAI kernel 在 NPU 上执行。前面的 generated `.cpp` 主要是 host wrapper、tiling、workspace 和 layout glue。

## 12. 输出回到 PyTorch 阶段

输出链路：

```text
FAInferFp16 写入 deviceO
  -> deviceO 对应 output_code.py 中的 buf11
  -> C++ wrapper return 0
  -> output_code.py 继续执行
  -> triton_poi_fused_6 将 buf11 copy/重排到 contiguous buf13
  -> output_code.py return (buf13, )
  -> smoke test 中 out = compiled(...)
  -> out 与 torch.nn.functional.scaled_dot_product_attention(q, k, v) 对比
```

smoke 日志中的最终结果：

```text
out shape: (1, 8, 128, 128) stride: (131072, 16384, 128, 1)
max_abs_diff: 0.000244140625
CATLASS FAI MVP smoke test passed
```

精度校验阈值：

```text
rtol = 5e-2
atol = 5e-2
```

因此本次 smoke 证明的是 phase-0 MVP 的完整端到端链路：PyTorch FlexAttention compiled graph 确实进入 CATLASS FAI wrapper，wrapper 确实 include 并 launch 真实 `FAInferFp16` AscendC kernel，输出可以通过 SDPA reference correctness check。

## 13. 阶段与产物总表

| 阶段 | 主要代码 | 生成/整理产物 | 作用 |
| --- | --- | --- | --- |
| Python smoke | `run_catlass_fai_mvp.py` | `selected/logs/*.log` | 构造 Q/K/V，调用 compiled FlexAttention，对比 SDPA |
| Dynamo/HOP | PyTorch FlexAttention HOP | `selected/inductor_debug/fx_graph_*.py` | 捕获 `torch.ops.higher_order.flex_attention` |
| NPU validation | `torch_npu/__init__.py` | 无单独产物 | 允许 FlexAttention 接受 NPU tensor |
| NPU lowering | `torch_npu/_inductor/kernel/flex_attention*.py` | `ir_pre_fusion.txt`, `ir_post_fusion.txt` | 选择 CATLASS FAI MVP，生成 `CATLASSTemplateBuffer` |
| CATLASS codegen | `torch_npu/_inductor/codegen/catlass/fai_template.py` | `selected/generated_catlass/*.cpp` | 生成 wrapper `.cpp` |
| AscendC source | `catlass-flexatten/examples/23_flash_attention_infer` | `selected/source_refs/*.cpp` | 提供真实 `FAInferFp16` kernel body 和 tiling |
| CodeCache compile | `torch_npu/_inductor/codecache.py` | `selected/generated_catlass/*.so` | Bisheng 编译 wrapper + included kernel 为 `.so` |
| Runtime load/call | `selected/inductor_debug/output_code.py` | `output_code.py` | `async_compile.catlass` 加载 `.so`，forward 调 `catlass_fused_5` |
| Wrapper runtime | generated wrapper `.cpp` | `.so` 内导出函数 | workspace、tiling、pack、launch kernel |
| NPU execution | `FAInferFp16` | output tensor | 真正在 NPU 上计算 attention |
| Output postprocess | `output_code.py` Triton glue | `buf13` | 将 token-major output copy/重排成 contiguous output |

## 14. 复查命令

在容器内复查 generated wrapper：

```bash
cd /home/whzhang/pytorch-flexatten
grep -R "FAInferFp16\|fai_kernel.cpp\|fai_tiling.cpp\|PT_EXPORT\|GetFATilingParam" \
  -n test_flex_atten_catlass/smoke_artifacts_20260430/selected/generated_catlass \
  --include="*.cpp"
```

复查 Inductor Python runtime：

```bash
grep -n "async_compile.catlass\|catlass_fused_5\|workspace_0\|stream0" \
  test_flex_atten_catlass/smoke_artifacts_20260430/selected/inductor_debug/output_code.py
```

复查真实 AscendC kernel body：

```bash
grep -R "FAInferFp16\|class FAInferKernel\|GetFATilingParam" \
  -n test_flex_atten_catlass/smoke_artifacts_20260430/selected/source_refs
```

复查 CodeCache/Bisheng 编译入口：

```bash
grep -n "catlass_compile_command\|class CATLASSCodeCache\|def compile" \
  torch_npu/_inductor/codecache.py
```

复查原始 cache 完整清单：

```bash
sed -n '1,220p' test_flex_atten_catlass/smoke_artifacts_20260430/MANIFEST.md
```

复查 smoke 结果：

```bash
grep -n "out shape\|max_abs_diff\|smoke test passed" \
  test_flex_atten_catlass/smoke_artifacts_20260430/selected/logs/*.log
```

## 15. 和参考分析的一致性与补充

与参考分析一致的部分：

- `run_catlass_fai_mvp.py` 通过 `torch.compile(flex_attention)` 和 `BACKEND=CATLASS_FAI` 触发 CATLASS FAI MVP。
- torch_npu lowering 通过 guard 后创建 `CATLASSTemplateBuffer`。
- `fai_template.py` 生成的是 CATLASS FAI wrapper `.cpp`。
- wrapper 通过 `#include "fai_kernel.cpp"` 和 `#include "fai_tiling.cpp"` 纳入真实 AscendC FAI 源码。
- Bisheng 把 generated wrapper 与 included AscendC source 编译为 `.so`。
- `output_code.py` 通过 `async_compile.catlass` 加载/编译该 `.so`，forward 时调用导出的 `catlass_fused_5`。
- C++ wrapper 负责 workspace、metadata、tiling、layout pack，并最终 launch `FAInferFp16`。

本次补充确认的部分：

- 仓库中整理了 smoke test 的关键中间文件快照，包括 generated wrapper `.cpp/.so`、Inductor debug、日志、真实 CATLASS FAI source refs 和完整 manifest。
- 原始 full cache 约 450 MB，主要由 `precompiled.h.gch` 占用，因此未全量提交，只提交可审计关键产物。
- `output_code.py` 中除了 CATLASS FAI 调用外，还包含若干 Triton pointwise/default-mask/layout-copy glue，这些不是 CATLASS FAI kernel body。
- 当前 MVP 的性能路径包含 wrapper 内 layout pack；后续优化应优先减少 pack/copy，支持更自然的 token-major 输入或在上游 layout planning 中直接产出 FAI 友好的 layout。

一句话总结：`fai_template.py` 生成 Inductor/CATLASS wrapper；wrapper include `catlass-flexatten` 的真实 FAI kernel/tiling 源码；CodeCache 使用 Bisheng 编译成 `.so`；Inductor runtime 的 `output_code.py` 通过 `async_compile.catlass` 加载并调用 `catlass_fused_5`；该函数准备 workspace、tiling、layout pack，然后 launch `FAInferFp16`，结果写回 PyTorch output tensor 并通过 smoke test 的 SDPA 精度校验。
