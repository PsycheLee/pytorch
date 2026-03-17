# 【合入来源】

- [x] 重构优化
- [ ] 需求
- [ ] 问题单
- [ ] issue/工单
- [ ] 资料更新

# 【修改方案】

本 PR 新增了 `benchmarks/validator/` 内核级精度验证框架，用于验证 torch.compile 编译后模型相对于 eager mode 参考实现的数值精度。主要组件和交互如下：

## 1. 核心模块架构

| 模块 | 功能描述 |
|------|----------|
| `session.py` | 核心编排逻辑 - Hook 安装、eager 执行、验证逻辑 |
| `schema.py` | 数据结构定义 (`KernelInfo`, `CaptureRecord`, `ComparisonResult`, `ValidationReport`) |
| `auto.py` | 最小侵入式的自动启用 API，全局状态管理 |
| `backends.py` | 不同后端加速器的适配器抽象（当前支持 NPU Triton） |
| `buffer_mapping.py` | 在图 lowering 过程中建立 buffer 名称到 FX 节点的映射 |
| `captors.py` | 运行时内核 I/O 捕获抽象 |
| `comparator.py` | 基于 `torch.allclose` 的张量比较逻辑 |
| `report.py` | 验证结果报告器框架 |

## 2. 工作流程

### 阶段 1：编译时 Hook 安装

- Hook `aot_module_simplified` 捕获真实 flat args
- Hook `GraphLowering.__init__` 跟踪图分区
- Hook `GraphLowering.run_node` 建立 buffer 映射
- Hook `BackendAdapter.define_kernel` 提取内核元数据

### 阶段 2：Eager 参考值生成

- 通过 `fx.Interpreter` 在 eager 模式下执行前向/推理图
- 将所有节点值存储在 `_eager_env` 中
- 通过 `buffer_to_value_spec` 映射提取 buffer 值

### 阶段 3：运行时 I/O 捕获

- Hook `Autotuner.run()` 捕获内核 I/O
- 解析 `triton_meta['signature']` 分类输入/输出
- 在执行前后克隆张量

### 阶段 4：精度对比

- 将运行时捕获与编译时 `KernelInfo` 匹配
- 对每个内核：用 eager 参考值替换输入，重新执行，比较输出
- 计算绝对/相对差异、不匹配比例

## 3. 修改涉及的主要交互组件

- **PyTorch Inductor**: 通过 hook `GraphLowering` 干预图 lowering 过程
- **AOT Autograd**: 通过 hook `aot_module_simplified` 获取真实参数
- **Triton Autotuner**: 通过 hook `CachingAutotuner.run()` 捕获内核 I/O
- **NPU 后端**: 通过 `NPUTritonAdapter` 适配 NPU Triton 调度器

# 【资料变更】

本 PR 新增 `benchmarks/validator/README.md` 文档，详细说明了：
- 模块概述和核心特性
- 安装和快速开始指南
- 架构设计和工作流程
- 配置选项和环境变量
- 输出示例和扩展指南

# 【接口变更】

**新增公共 API** (`benchmarks/validator/__init__.py`):

```python
# 自动 API（推荐）
validator.enable()          # 安装编译时 hooks
validator.capture()         # 上下文管理器，激活 I/O 捕获
validator.start_capture()   # 手动激活捕获
validator.stop_capture()    # 停止捕获
validator.report()          # 生成验证报告
validator.disable()         # 移除所有 hooks

# 会话 API
validator.PrecisionSession  # 精度验证会话类

# 数据类
validator.ValidationReport       # 验证报告
validator.ComparisonResult       # 比较结果
validator.KernelInfo             # 内核元数据
```

**环境变量**:

| 变量名 | 说明 |
|--------|------|
| `VALIDATOR_ENABLE` | 设置为 `1` 时导入时自动启用 |
| `VALIDATOR_DEBUG` | 启用详细调试输出 |

# 【功能验证】

## 测试场景

1. **基础功能测试**: 使用简单模型（如 MLP）验证 forward 和 backward pass 的精度验证
2. **多内核模型测试**: 使用包含多个 fused kernel 的复杂模型
3. **NPU 后端测试**: 在 NPU 环境下验证 `npu_triton` 后端适配

## 测试方法

```python
# 示例测试代码
import torch
import torch.nn as nn
import validator

# 启用 validator
validator.enable()

# 定义模型
model = nn.Sequential(
    nn.Linear(128, 256),
    nn.ReLU(),
    nn.Linear(256, 10)
)
compiled = torch.compile(model, backend="inductor")

# 执行验证
x = torch.randn(32, 128)
with validator.capture():
    output = compiled(x)

# 生成报告
report = validator.report()
validator.disable()
```

## 自验证方式

- 验证报告输出包含每个内核的 PASS/FAIL 状态
- 对于 FAIL 的内核，显示最大/平均绝对差异、相对差异和不匹配比例
- 汇总统计显示总数、通过数、失败数、错误数和跳过数

# 【CheckList】

- [x] 代码注释完备，正确记录错误日志
- [x] 代码实现进行了返回值、空指针等校验
- [x] PR标题正确使用类型标签，如：feat、fix、refactor、docs、test等
- [x] PR持续集成流水线（CI）执行通过，代码检查无异常

---

# 【Validator 模块介绍】

## 概述

Validator 是一个专为 PyTorch 编译模型设计的内核级精度验证框架。它通过比较编译后内核（如 Triton kernels）的输出与 eager mode 参考实现的数值，实现对模型精度的细粒度验证。

## 核心特性

- **内核级隔离验证**: 每个 fused kernel 都被独立验证，上游的精度误差不会传播到下游，从而精确定位问题内核
- **输入替换重执行**: 通过将内核的输入替换为 eager 参考值后重新执行，确保验证的准确性
- **编译时+运行时协同**: 编译时提取内核元数据、建立 buffer 映射、运行 eager interpreter；运行时捕获内核 I/O、匹配内核信息、执行精度比较
- **多后端支持**: 可扩展的适配器架构，当前支持 NPU Triton
- **最小侵入性**: 自动 API 仅需 3 行代码即可启用
- **详细报告**: 提供每个内核的比较指标，包括绝对/相对差异和不匹配比例
- **支持前向和反向**: 可验证前向传播和反向传播的内核

## 工作方式

### 技术流程

**编译时阶段**:
- Hook GraphLowering.__init__ 创建 GraphContext
- Hook GraphLowering.run_node 建立 buffer 映射
- Hook define_kernel 提取 KernelInfo
- fx.Interpreter eager 执行生成参考值

**运行时阶段**:
- Hook Autotuner.run() 捕获内核 I/O

**验证阶段**:
- 匹配 Capture 与 KernelInfo
- 输入替换后重执行，对比输出
- 生成 ComparisonResult

### 架构设计

Validator 采用分层架构设计：

1. **数据层** (`schema.py`): 定义所有核心数据结构
   - `KernelInfo`: 内核元数据（buffer 名称、arg 映射等）
   - `CaptureRecord`: 运行时 I/O 捕获记录
   - `ComparisonResult`: 单个输出的比较结果
   - `ValidationReport`: 完整验证报告

2. **适配层** (`backends.py`): 后端适配器抽象
   - `BackendAdapter`: 定义后端接口
   - `NPUTritonAdapter`: NPU Triton 后端实现

3. **捕获层** (`captors.py`): 运行时 I/O 捕获
   - `IOCaptor`: 抽象基类
   - `NPUTritonIOCaptor`: NPU Triton 捕获器实现

4. **会话层** (`session.py`): 核心编排逻辑
   - `PrecisionSession`: 管理整个验证流程

5. **接口层** (`auto.py`): 用户 API
   - 提供自动启用/禁用/捕获/报告接口

6. **工具层**:
   - `buffer_mapping.py`: Buffer 到 FX 节点的映射
   - `comparator.py`: 张量比较逻辑
   - `report.py`: 结果报告器

## 使能方式

### 方式一：自动 API（推荐）

最简单的方式，仅需 3 行代码即可启用：

```python
import validator

validator.enable()              # 安装编译时 hooks
with validator.capture():       # 激活捕获
    output = compiled_model(x)
validator.report()              # 生成报告
```

### 方式二：环境变量自动启用

设置环境变量后，导入时自动启用并在进程退出时生成报告：

```bash
export VALIDATOR_ENABLE=1
export VALIDATOR_DEBUG=1  # 可选，启用调试输出
python your_model.py
```

### 方式三：会话 API（编程式控制）

```python
from validator import PrecisionSession

with PrecisionSession(accelerator="npu_triton", atol=1e-5) as session:
    compiled_model = torch.compile(model)
    report = session.validate(compiled_model, x, loss_fn=loss_fn)
```

### 配置参数

| 参数 | 类型 | 说明 | 默认值 |
|------|------|------|--------|
| `accelerator` | str / BackendAdapter / None | 后端名称（`"npu_triton"`），或 `None` 自动检测 | `None` |
| `atol` | float | 绝对容差 | `1e-5` |
| `rtol` | float | 相对容差 | `1e-5` |
| `reporters` | list[Reporter] | 自定义报告器列表 | `[ConsoleReporter()]` |
| `verbose` | bool | 启用详细调试输出 | `False` |

### 支持的后端

当前支持：
- **NPU Triton** (`npu_triton`): 通过 `NPUTritonAdapter` 适配

扩展方式：实现 `BackendAdapter` 接口并注册到 `BACKEND_REGISTRY`。

### 输出报告示例

```
================================================================================
  Validator Precision Validation Report
  Accelerator: npu_triton | Time: 2026-03-16 10:30:45
================================================================================

  ── Kernel-Level Results ──
  Graph 0:
    [PASS] kernel_0_0 (triton_<...>) output[0] (torch.float32, [128, 256]):
            max_abs_diff  = 1.234567e-07
            mean_abs_diff = 4.567890e-08
            max_rel_diff  = 1.234567e-06
    [FAIL] kernel_0_1 (triton_<...>) output[0] (torch.float32, [64, 128]):
            max_abs_diff  = 1.234567e-04
            mean_abs_diff = 5.678901e-05
            max_rel_diff  = 2.345678e-03
            mismatched    = 1234/8192 (15.07%)
            WARNING: partial input replacement

  ── Summary ──
  Kernel: 45 total | 42 pass | 2 fail | 0 error | 1 skip
  Tolerance: atol=1e-05, rtol=1e-05
================================================================================
```

### 扩展 Validator

#### 添加新后端

实现 `BackendAdapter` 接口：

```python
from validator.backends import BackendAdapter, BACKEND_REGISTRY

class MyBackendAdapter(BackendAdapter):
    name = "my_backend"

    def is_available(self) -> bool:
        # 检查后端是否可用
        ...

    def install_scheduling_hook(self, patcher, session, on_define_kernel):
        # Hook 到后端的内核定义
        ...

    def create_io_captor(self):
        # 返回此后端的 IOCaptor 实例
        ...

# 注册后端
BACKEND_REGISTRY["my_backend"] = MyBackendAdapter
```

#### 添加自定义报告器

实现 `Reporter` 接口：

```python
from validator.report import Reporter

class MyReporter(Reporter):
    def report(self, validation_report: ValidationReport) -> None:
        # 自定义报告逻辑
        ...

# 使用
with PrecisionSession(reporters=[MyReporter()]) as session:
    ...
```

## 使用场景

Validator 特别适用于以下场景：

1. **验证新后端实现**: 在开发新的加速器后端时，验证编译后内核的数值正确性
2. **捕获精度回归**: 在编译优化变更后，快速检测是否引入了精度问题
3. **调试数值差异**: 当模型在编译后出现精度问题时，快速定位到具体的问题内核
4. **验证内核正确性**: 确保内核融合和 lowering pass 的正确性
