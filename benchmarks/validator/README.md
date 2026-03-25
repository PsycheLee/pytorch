# Validator — 融合 Kernel 精度校验框架

## 概述

Validator 是一个面向 PyTorch `torch.compile` 编译模型的 **kernel 级精度校验工具**。它通过 hook Inductor 编译流程，自动提取每个融合 kernel 的元数据，在运行时捕获 kernel 的实际输入输出，并与 FX Interpreter eager 模式下的参考值逐 kernel 对比，从而定位端到端精度测试无法暴露的细粒度数值问题。

典型应用场景：

- 验证新后端实现（NPU Triton、MLIR、DVM 等）的数值正确性
- 排查编译优化引入的精度回退
- 调试生产模型中的数值异常
- 验证 kernel 融合与 lowering pass 的正确性

## 支持的后端

| 后端名称 | 调度层 | 运行时捕获点 | 适用场景 |
|----------|--------|-------------|---------|
| `gpu_triton` | `TritonScheduling` | `CachingAutotuner.run` | GPU + Triton |
| `npu_triton` | `NPUTritonScheduling` | `NPUCachingAutotuner.run` | NPU + Triton |
| `npu_mlir` | `NpuMlirScheduling` | `NpuMlirCompiler.run` | NPU + MLIR |
| `npu_dvm` | `NpuMlirScheduling` (DVM patch) | `dvm.kernel` + MLIR fallback | NPU + DVM |

未指定 `accelerator` 时，按 `gpu_triton → npu_triton → npu_mlir → npu_dvm` 顺序自动检测可用后端。

## 快速开始

### Auto API（推荐）

最小侵入方式，只需三步——enable、capture、report：

```python
import torch
import validator

# 1. 安装编译期 hook
validator.enable(accelerator="gpu_triton", atol=1e-5, rtol=1e-5)

# 2. 正常编译和运行模型，在需要校验的执行区间开启捕获
compiled_model = torch.compile(model, backend="inductor")

with validator.capture():
    output = compiled_model(x)
    loss = criterion(output, target)
    loss.backward()  # 同时校验 backward kernel

# 3. 生成校验报告
report = validator.report()

# 4. 清理
validator.disable()
```

### Session API

需要更精细控制时，直接使用 `PrecisionSession`：

```python
from validator import PrecisionSession

with PrecisionSession(accelerator="npu_triton", atol=1e-3, rtol=1e-3) as session:
    compiled_model = torch.compile(model, backend="inductor")

    report = session.validate(
        compiled_model, x,
        loss_fn=lambda out: criterion(out, target),
    )
```

`session.validate()` 内部完成捕获和校验的完整流程，适合封装在测试用例中。

### 环境变量自动启用

设置 `VALIDATOR_ENABLE=1` 后，`import validator` 时自动安装 hook 并开启全局捕获，进程退出时自动输出报告：

```bash
VALIDATOR_ENABLE=1 python train.py
```

## 架构与工作流

### 模块结构

```
validator/
├── __init__.py          # 公开 API，环境变量自动启用
├── auto.py              # enable/disable/capture/report 全局 API
├── session.py           # PrecisionSession 编排层
├── hooks.py             # GraphLowering + aot_module_simplified 编译期 hook
├── backends.py          # BackendAdapter 抽象 + 4 种后端实现
├── captors.py           # IOCaptor 运行时 kernel I/O 捕获
├── eager.py             # FX Interpreter eager 执行 + buffer 值提取
├── buffer_mapping.py    # Inductor buffer 名 ↔ FX 节点映射
├── kernel_validation.py # kernel 匹配、重执行、精度对比
├── comparator.py        # TensorComparator (torch.allclose)
├── report.py            # Reporter 框架 + ConsoleReporter
├── schema.py            # 核心数据结构定义
└── _utils.py            # 调试辅助工具
```

### 核心数据结构

| 类 | 说明 |
|----|------|
| `CompileSession` | 一次 `torch.compile` 会话，包含多个 `GraphContext` |
| `GraphContext` | 单个计算图分区，持有 `GraphModule`、buffer 映射、kernel 列表、eager 参考值 |
| `KernelInfo` | 编译期提取的 kernel 元数据：buffer 名列表、arg_to_buffer 映射、inplace 映射 |
| `CaptureRecord` | 运行时捕获的单次 kernel 调用：输入输出 tensor、raw_args、索引 |
| `ComparisonResult` | 单个输出 tensor 的精度对比结果 |
| `KernelReport` | 单个 kernel 的聚合报告（所有输入输出对比 + 状态） |
| `ValidationReport` | 完整校验报告 |

### 端到端工作流

```
┌─────────────────────────────────────────────────────────────┐
│                       编译期 (Compile-Time)                  │
│                                                             │
│  hook aot_module_simplified → 捕获 real_flat_args            │
│  hook GraphLowering.__init__ → 创建 GraphContext            │
│  hook GraphLowering.run_node → 建立 buffer ↔ FX 节点映射    │
│  hook define_kernel → 提取 KernelInfo (buffer 名, arg 映射)  │
│  hook compile_to_module → 包装 mod.call 保存运行时参数       │
│                                                             │
├─────────────────────────────────────────────────────────────┤
│                       运行期 (Runtime)                       │
│                                                             │
│  IOCaptor hook Autotuner/Compiler.run：                      │
│    → 解析 triton_meta signature 分类 in/out/in_out 参数      │
│    → clone 输入 (执行前) 和输出 (执行后)                      │
│    → 生成 CaptureRecord                                      │
│                                                             │
├─────────────────────────────────────────────────────────────┤
│                       校验期 (Validation)                    │
│                                                             │
│  1. 延迟 eager 执行：                                        │
│     用运行时保存的 call_args 运行 fx.Interpreter              │
│     → 填充 buffer_values (所有 buffer 的 eager 参考值)        │
│                                                             │
│  2. Kernel 匹配：                                            │
│     按 kernel_name FIFO 匹配 CaptureRecord → KernelInfo      │
│                                                             │
│  3. 输入替换 + 重执行：                                       │
│     将 runtime args 中的 tensor 替换为 eager buffer 值        │
│     → 调用原始 kernel run → 得到隔离的 kernel 输出             │
│     → 与 eager buffer 参考值对比 (torch.allclose)             │
│                                                             │
│  4. 报告生成                                                 │
└─────────────────────────────────────────────────────────────┘
```

**输入替换**是本工具的关键设计：直接对比 runtime captured 输出和 eager 参考值会导致上游 kernel 的误差累积传播，无法定位真正出问题的 kernel。通过将 kernel 输入替换为 eager 参考值后重新执行，可以隔离每个 kernel 自身的精度行为。

## 配置参数

### `validator.enable()` / `PrecisionSession.__init__`

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| `accelerator` | `str \| None` | `None` (自动检测) | 后端名称：`"gpu_triton"`, `"npu_triton"`, `"npu_mlir"`, `"npu_dvm"` |
| `atol` | `float` | `1e-5` | `torch.allclose` 绝对容差 |
| `rtol` | `float` | `1e-5` | `torch.allclose` 相对容差 |
| `reporters` | `list[Reporter]` | `[ConsoleReporter()]` | 报告输出器列表 |
| `verbose` | `bool` | `False` | 开启调试输出（等同 `VALIDATOR_DEBUG=1`） |
| `cpu_offload` | `bool` | `False` | 捕获的 tensor 立即转移到 CPU，降低 GPU 峰值显存 |
| `dump_dir` | `str \| None` | `None` | 设置后，精度异常的 kernel 的 I/O 数据自动保存到该目录 |

### 环境变量

| 变量 | 说明 |
|------|------|
| `VALIDATOR_ENABLE=1` | import 时自动启用，进程退出时自动报告 |
| `VALIDATOR_DEBUG=1` | 输出详细的编译期/运行时调试信息 |

## 失败 Kernel 数据 Dump

当设置了 `dump_dir` 参数时，校验过程中发现的精度异常（FAIL）kernel 的 I/O 数据会自动保存为 `.pt` 文件，便于离线分析。

### 用法

```python
validator.enable(accelerator="gpu_triton", dump_dir="/tmp/validator_dump")

with validator.capture():
    output = compiled_model(x)

report = validator.report()
# 如果有 FAIL kernel，数据自动保存到 /tmp/validator_dump/
validator.disable()
```

不设置 `dump_dir` 时行为与之前完全一致，无任何额外开销。

### 保存内容

每个失败 kernel 对应一个 `{kernel_id}.pt` 文件，通过 `torch.load()` 加载后得到：

```python
data = torch.load("/tmp/validator_dump/kernel_0_3.pt")

data["kernel_id"]         # "kernel_0_3"
data["kernel_name"]       # "triton_poi_fused_add_mul_0"
data["eager_inputs"]      # {buf_name: Tensor} — 标杆输入
data["eager_outputs"]     # {buf_name: Tensor} — 标杆输出（期望值）
data["captured_outputs"]  # [Tensor, ...]      — 运行时实际输出
data["comparison"]        # [dict, ...]        — 精度指标 (max_abs_diff 等)
```

### 离线分析示例

```python
data = torch.load("/tmp/validator_dump/kernel_0_3.pt")

for buf_name, ref in data["eager_outputs"].items():
    print(f"\n{buf_name}: shape={list(ref.shape)}, dtype={ref.dtype}")

for i, actual in enumerate(data["captured_outputs"]):
    diff = (ref.float() - actual.float()).abs()
    print(f"  output[{i}]: max_diff={diff.max():.6e}, mean_diff={diff.mean():.6e}")
```

## 输出示例

```
================================================================================
  Validator Precision Validation Report
  Accelerator: gpu_triton | Time: 2026-03-24 10:30:45
================================================================================

  ── Graph-Level Results ──

    [PASS] Graph 0 (GraphModule.0) [inference]:
        [pass] output[0] (torch.float32, [128, 256]):
                max_abs=1.234567e-07, mean_abs=4.567890e-08, max_rel=1.234567e-06

  ── Kernel-Level Results ──

  Graph 0:
    graph type: inference
    kernel count: 3

    [PASS] kernel_0_0:
        kernel_name: triton_poi_fused_relu_0
        in_bufs: ['arg0_1']
        out_bufs: ['buf0']
        outputs:
            [pass] output[0] (torch.float32, [128, 256]):
                max_abs=1.234567e-07, mean_abs=4.567890e-08, max_rel=1.234567e-06

    [FAIL] kernel_0_1:
        kernel_name: triton_poi_fused_add_mul_1
        in_bufs: ['buf0', 'arg1_1']
        out_bufs: ['buf1']
        inputs:
            in_ptr0 (buf0): "torch.float32, [128, 256]"
                max_abs=0.000000e+00, mean_abs=0.000000e+00, max_rel=0.000000e+00
            in_ptr1 (arg1_1): "torch.float32, [256]"
                max_abs=0.000000e+00, mean_abs=0.000000e+00, max_rel=0.000000e+00
        outputs:
            [fail] output[0] (torch.float32, [128, 256]):
                max_abs=1.234567e-04, mean_abs=5.678901e-05, max_rel=2.345678e-03
                    mismatched = 1234/32768 (3.77%)

  ── Summary ──
  Kernels: 3 total | 2 pass | 1 fail | 0 skip
  Outputs: 3 total | 2 pass | 1 fail | 0 error | 0 skip
  Tolerance: atol=1e-05, rtol=1e-05
================================================================================
```

## 扩展开发

### 添加新后端

实现 `BackendAdapter` 接口并注册：

```python
from validator.backends import BackendAdapter, BACKEND_REGISTRY

class MyBackendAdapter(BackendAdapter):
    name = "my_backend"

    def is_available(self) -> bool:
        ...

    def install_scheduling_hook(self, patcher, session, on_define_kernel):
        # hook 后端的 define_kernel，在 kernel 定义时回调 on_define_kernel
        # 传入 node_schedule、kernel_name、graph_context、arg_to_buffer 等
        ...

    def create_io_captor(self, cpu_offload=False):
        # 返回一个 IOCaptor 实例，hook 后端的 kernel run 函数
        ...

BACKEND_REGISTRY["my_backend"] = MyBackendAdapter
```

### 自定义 Reporter

实现 `Reporter` 接口：

```python
from validator.report import Reporter
from validator.schema import ValidationReport

class JsonFileReporter(Reporter):
    def __init__(self, path: str):
        self.path = path

    def report(self, vr: ValidationReport) -> None:
        # 将报告写入 JSON 文件
        ...
```

使用时传入 `reporters` 参数：

```python
validator.enable(reporters=[ConsoleReporter(), JsonFileReporter("report.json")])
```

## 已知限制

- eager 参考值通过 `fx.Interpreter` 在加速器上执行完整图获得，大模型场景下可能需要配合 `cpu_offload=True` 降低显存压力
- 分解算子产生的内部中间 buffer 会被自动跳过（无法与 FX 节点直接对应）
- `embedding_dense_backward` 等 in-place 累加类 kernel 的 `in_out_ptr` 输出因 replay 不稳定性会被标记为 SKIP
- Dynamic shape 场景下同一 kernel 模板可能被多次调用，框架通过队列重填机制支持匹配，但极端情况下可能出现匹配偏差
