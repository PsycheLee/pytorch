# Validator — PyTorch Inductor 编译精度验证工具

Validator 是一个针对 `torch.compile` (Inductor 后端) 的**算子级精度验证工具**。它通过对比编译后融合算子(fused kernel)的输出与 FX Interpreter 逐算子 eager 执行的参考值，在**单个 kernel 粒度**上检测精度偏差，帮助开发者定位编译引入的数值问题。

## 核心特性

- **Kernel 级精度检测**：不仅验证模型最终输出，而是深入到每一个编译器融合算子，独立验证其数值正确性
- **多 Step / 多次调用支持**：基于 Invocation 的架构设计，每次编译图调用独立跟踪、独立生成 eager 参考值、独立比对，消除多 step 训练/推理中的交叉污染
- **多后端支持**：覆盖 GPU Triton、NPU Triton、NPU MLIR、NPU DVM 四种后端
- **dtype 感知容差策略**：根据张量数据类型自动选择合适的 atol/rtol 阈值
- **零侵入式接入**：通过环境变量即可自动启用，无需修改模型代码

## 技术路线

### 问题背景

`torch.compile` 通过 Inductor 后端将 PyTorch 模型编译为高效的融合算子。编译过程中的算子融合、内存优化、数值变换等操作可能引入精度偏差。传统的端到端输出比对难以定位具体的精度问题来源，且在多 step 训练场景下容易产生误报。

### 解决思路

Validator 采用**编译时元数据提取 + 运行时 I/O 捕获 + 逐 kernel 回放比对**的三阶段方案：

1. **编译时 (Compile Time)**：通过 monkey-patch Inductor 内部接口 (`GraphLowering`、`define_kernel`) 提取每个融合算子的元数据——buffer 名称、参数映射、输入/输出关系
2. **运行时 (Runtime)**：hook autotuner 的 `run()` 方法，捕获每个 kernel 调用的实际输入/输出张量
3. **验证时 (Validation Time)**：用相同的图输入运行 FX Interpreter 获取 eager 参考值，将编译后 kernel 的输入替换为 eager 参考值后重新执行，对比输出差异

### Invocation-Based 架构

Validator 以**单次图调用 (Invocation)** 为验证单元。每当一个编译图在运行时被调用一次，系统会：

1. 创建独立的 `InvocationRecord`，保存该次调用的输入参数
2. 将该次调用中产生的所有 kernel 捕获记录关联到此 Invocation
3. 在验证阶段用该 Invocation 的输入独立运行 eager interpreter，生成专属的 buffer 参考值
4. 在该 Invocation 内部进行 kernel 匹配和精度比对

这种设计确保多 step 训练中每个 step 使用各自的 eager 参考值，避免了跨 step 的数据污染和假失败。

## 整体架构

```
                        ┌──────────────────────────────────────────┐
                        │            torch.compile                 │
                        │         (Inductor Backend)               │
                        └──────────┬───────────────────────────────┘
                                   │
                   ┌───────────────┼───────────────┐
                   ▼                               ▼
         ┌─────────────────┐             ┌─────────────────┐
         │   Compile Time  │             │    Runtime       │
         │                 │             │                  │
         │  hooks.py       │             │  captors.py      │
         │  ├ GraphLowering│             │  ├ IOCaptor      │
         │  │  __init__    │             │  │  .run() hook  │
         │  │  run_node    │             │  │  → CaptureRec │
         │  │  compile_to_ │             │  │               │
         │  │  module      │             │  hooks.py        │
         │  │              │             │  ├ wrapped_call  │
         │  ├ define_kernel│             │  │  → Invocation │
         │  │  callback    │             │  │    Record     │
         │  │              │             │  │               │
         │  buffer_mapping │             │                  │
         │  ├ BufferFxMap  │             │                  │
         └────────┬────────┘             └────────┬────────┘
                  │                               │
                  │    GraphContext                │   InvocationRecord
                  │    ├ kernels[]                 │   ├ call_args
                  │    ├ buffer_to_fx_node         │   ├ captures[]
                  │    ├ graph_module              │   ├ compiled_outputs
                  │                               │
                  └───────────────┬───────────────┘
                                  │
                                  ▼
                        ┌─────────────────┐
                        │  Validation     │
                        │                 │
                        │  eager.py       │
                        │  ├ FX Interp    │──► buffer_values (per inv)
                        │  │              │
                        │  kernel_valid.. │
                        │  ├ match inv    │
                        │  ├ reexec w/    │
                        │  │ eager inputs │
                        │  ├ compare      │──► KernelReport (PASS/FAIL)
                        │                 │
                        │  comparator.py  │
                        │  ├ dtype-aware  │
                        │  │ tolerances   │
                        └─────────────────┘
```

### 模块职责

| 模块 | 职责 |
|------|------|
| `schema.py` | 数据结构定义：`KernelInfo`、`CaptureRecord`、`InvocationRecord`、`GraphContext`、`CompileSession` 等 |
| `hooks.py` | 编译时 hook：patch `GraphLowering` 提取图元数据，patch `compile_to_module` 追踪运行时 Invocation 边界 |
| `backends.py` | 后端适配层：`BackendAdapter` 抽象基类及四种后端的实现，处理 `define_kernel` hook 和 IOCaptor 创建 |
| `captors.py` | 运行时 I/O 捕获：hook autotuner `run()` 记录每个 kernel 调用的输入/输出张量 |
| `buffer_mapping.py` | Buffer-FX 映射：追踪 Inductor buffer 名称与 FX 图节点的对应关系 |
| `eager.py` | Eager 参考值生成：通过 FX Interpreter 逐节点执行，为每个 Invocation 生成独立的 buffer 参考值 |
| `kernel_validation.py` | 核心验证逻辑：per-invocation kernel 匹配、eager 输入替换、kernel 重执行、精度比对 |
| `comparator.py` | 张量比较器：dtype 感知的容差策略，支持精确匹配（整型）和近似匹配（浮点型） |
| `session.py` | 会话编排层：`PrecisionSession` 组织整个验证流程 |
| `auto.py` | 自动化 API：`enable()`/`capture()`/`report()` 全局接口 |
| `report.py` | 结果报告：控制台格式化输出 |

## 使用方法

### 方式一：Session API（推荐用于单次验证）

```python
import torch
import validator

model = MyModel().cuda()
compiled = torch.compile(model, backend="inductor")

# 先运行一次触发编译
compiled(x)

# 在 Session 中验证
with validator.PrecisionSession() as session:
    compiled = torch.compile(model, backend="inductor")
    compiled(x)  # 触发编译

    report = session.validate(compiled, x)
    # 支持 forward + backward 验证
    # report = session.validate(compiled, x, loss_fn=lambda out: out.sum())
```

### 方式二：Auto API（推荐用于训练循环）

```python
import validator

# 1. 安装编译时 hooks
validator.enable()

# 2. 正常编译和预热
compiled_model = torch.compile(model, backend="inductor")
compiled_model(warmup_input)

# 3. 在 capture 范围内运行要验证的 step
with validator.capture():
    output = compiled_model(x)
    loss = criterion(output, target)
    loss.backward()

# 4. 生成验证报告
report = validator.report()

# 5. 清理
validator.disable()
```

也可以使用非上下文管理器的变体：

```python
validator.enable()

# ... 编译和预热 ...

validator.start_capture()
output = compiled_model(x)
loss.backward()
validator.stop_capture()

report = validator.report()
validator.disable()
```

### 方式三：环境变量自动启用（零代码修改）

```bash
VALIDATOR_ENABLE=1 python train.py
```

设置 `VALIDATOR_ENABLE=1` 后，`import validator` 时会自动安装所有 hooks 并开始捕获，进程退出时自动打印验证报告。

### 常用参数

```python
validator.enable(
    accelerator="gpu_triton",   # 后端选择，None 为自动检测
    verbose=True,               # 启用详细调试输出
    cpu_offload=True,           # 将捕获的张量卸载到 CPU，降低 GPU 内存峰值
    dump_dir="./failed_kernels" # 失败 kernel 的 I/O 数据保存目录
)
```

## 支持的后端

| 后端 | 注册名 | 适用平台 | 可用条件 |
|------|--------|----------|----------|
| GPU Triton | `gpu_triton` | NVIDIA GPU | `torch.cuda.is_available()` |
| NPU Triton | `npu_triton` | Ascend NPU | `torch_npu` 可导入 且 `TORCHINDUCTOR_NPU_BACKEND != "mlir"` |
| NPU MLIR | `npu_mlir` | Ascend NPU | `torch_npu` 可导入 且 `TORCHINDUCTOR_NPU_BACKEND in ("mlir", "")` |
| NPU DVM | `npu_dvm` | Ascend NPU | `torch_npu` 可导入 且 `TORCHINDUCTOR_NPU_BACKEND == "dvm"` |

不指定 `accelerator` 时，按 `gpu_triton → npu_triton → npu_mlir → npu_dvm` 的顺序自动检测。

## 容差策略

Validator 采用 **dtype 感知**的容差策略，根据张量数据类型自动选择合适的比较阈值：

| 数据类型 | atol | rtol | 比较方式 |
|---------|------|------|---------|
| `bool`、`int8`、`int16`、`int32`、`int64`、`uint8` | 0 | 0 | 精确匹配 |
| `float16` | 5e-3 | 5e-3 | `torch.allclose` |
| `bfloat16` | 1e-2 | 1e-2 | `torch.allclose` |
| `float32` | 1e-4 | 1e-4 | `torch.allclose` |
| `float64` | 1e-7 | 1e-7 | `torch.allclose` |
| `complex64` | 1e-4 | 1e-4 | `torch.allclose` |
| `complex128` | 1e-7 | 1e-7 | `torch.allclose` |

## 验证结果

### Kernel 状态

每个 kernel 的验证结果为以下状态之一：

- **PASS**：所有输出张量在容差范围内与 eager 参考值一致
- **FAIL**：存在输出张量超出容差阈值
- **SKIP**：缺少必要的元数据或参考值（如无 buffer 映射、初始化 kernel 等）
- **ERROR**：验证过程中出现异常

### 报告示例

```
================================================================================
  Validator Precision Validation Report
  Accelerator: gpu_triton | Time: 2025-07-15 10:30:00
================================================================================

  ── Graph-Level Results ──

    [PASS ] Graph 0 (GraphModule.0) [forward]:
        outputs:
        [pass ] output[0] (torch.float32, [2, 64]): max_abs=1.19e-07, mean_abs=2.31e-08, max_rel=3.45e-06

  ── Kernel-Level Results ──

Graph 0:
    graph name: GraphModule.0
    graph type: forward
    kernel count: 3
    gm:
        ...

    [PASS ] kernel_0_0:
        kernel_name: triton_poi_fused_relu_0
        in_bufs: ['arg0_1']
        out_bufs: ['buf0']
        inputs:
            in_ptr0 (arg0_1): runtime="torch.float32, [2, 64]" max_abs=0.00e+00, mean_abs=0.00e+00, max_rel=0.00e+00
        outputs:
            [pass ] output[0] (torch.float32, [2, 64]): max_abs=0.00e+00, mean_abs=0.00e+00, max_rel=0.00e+00

    [FAIL ] kernel_0_1:
        kernel_name: triton_red_fused_layer_norm_1
        in_bufs: ['buf0']
        out_bufs: ['buf1']
        inputs:
            in_ptr0 (buf0): runtime="torch.float16, [2, 64]" max_abs=1.2e-04, mean_abs=3.5e-05, max_rel=2.1e-03
        outputs:
            [fail ] output[0] (torch.float16, [2, 64]): max_abs=7.81e-03, mean_abs=1.23e-03, max_rel=5.67e-02
                        mismatched = 12/128 (9.38%)

  ── Summary ──
  Graphs:  1 total | 1 pass | 0 fail | 0 skip | 0 error
  Kernels: 3 total | 2 pass | 1 fail | 0 skip
  Outputs: 3 total | 2 pass | 1 fail | 0 error | 0 skip
  Tolerance: dtype_aware
================================================================================
```

对于多 step 场景，报告会按 Invocation 分组展示：

```
Graph 0:
    graph type: forward
    kernel count: 3

    --- Invocation 0 ---
    [PASS ] kernel_0_0: ...
    [PASS ] kernel_0_1: ...

    --- Invocation 1 ---
    [PASS ] kernel_0_0: ...
    [FAIL ] kernel_0_1: ...
```

### 失败 Kernel Dump

设置 `dump_dir` 后，每个失败的 kernel 会保存一个 `.pt` 文件，包含：

```python
data = torch.load("failed_kernels/kernel_0_1_inv0.pt")
data.keys()
# dict_keys(['kernel_id', 'kernel_name', 'graph_type', 'invocation_idx',
#            'in_bufs', 'out_bufs', 'eager_inputs', 'eager_outputs',
#            'comparison', 'captured_inputs', 'captured_outputs',
#            'arg_to_buffer', 'input_arg_names'])
```

## 环境变量

| 变量 | 默认值 | 说明 |
|------|--------|------|
| `VALIDATOR_ENABLE` | `0` | 设为 `1` 自动启用验证 |
| `VALIDATOR_DEBUG` | `0` | 设为 `1` 输出详细调试信息 |
| `VALIDATOR_COMPARE_ONLY_KERNEL_IO` | `0` | 设为 `1` 跳过 kernel 重执行，直接比对捕获的 I/O 与 eager 参考值 |
| `TORCHINDUCTOR_NPU_BACKEND` | `""` | NPU 后端选择：`mlir`、`dvm` 或空（默认 MLIR） |

## 验证流程详解

### 1. 编译时元数据提取

```
GraphLowering.__init__  →  创建 GraphContext, 捕获 real_flat_args
GraphLowering.run_node  →  追踪 buffer ↔ FX Node 映射 (BufferFxMapper)
define_kernel callback  →  记录每个 fused kernel 的 KernelInfo
compile_to_module       →  包装 mod.call 用于运行时 Invocation 边界追踪
```

### 2. 运行时 I/O 捕获

```
mod.call 被调用  →  创建 InvocationRecord, 保存 call_args
                    设置 _GLOBAL_CTX.current_invocation
autotuner.run    →  捕获 kernel 输入/输出 (CaptureRecord)
                    关联到当前 InvocationRecord.captures
mod.call 返回    →  保存 compiled_outputs, 清除 current_invocation
```

### 3. 验证阶段 (Per-Invocation)

```
对每个 GraphContext 的每个 InvocationRecord:
  1. 用 inv.call_args 运行 FX Interpreter → 填充 inv.buffer_values
  2. 用 g_ctx.kernels 构建新的 FIFO 队列
  3. 遍历 inv.captures, 按 kernel_name 匹配 KernelInfo
  4. 对每个匹配的 (KernelInfo, CaptureRecord):
     a. 将 kernel 输入替换为 inv.buffer_values 中的 eager 参考值
     b. 重新执行 kernel
     c. 用 TensorComparator 比对重执行输出与 eager 参考值
  5. 可选：比对图级别的编译输出与 eager 输出
```

## 依赖

- Python >= 3.10
- PyTorch >= 2.0 (需要 `torch.compile` / Inductor 支持)
- 可选：`torch_npu` (NPU 后端支持)
