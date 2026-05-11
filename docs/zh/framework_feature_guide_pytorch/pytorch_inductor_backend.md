# Inductor

## 概述

Inductor是torch.compile的默认后端编译器，负责将Dynamo捕获的FX Graph转换为高效的NPU可执行代码。Inductor通过算子融合、内存优化和自动代码生成，显著减少手动设计Tiling和管理内存的工作量。

### Inductor架构

Inductor后端主要包含以下组件：

| 组件 | 职责 |
|------|------|
| Lowering | 将高层ATen算子转换为底层实现（Triton kernel或融合算子） |
| Scheduler | 调度算子执行顺序，优化内存复用 |
| Codegen | 生成可执行的kernel代码 |
| FX Passes | 图级别优化（算子融合、常量折叠等） |
| Autotune | 自动搜索最优kernel配置 |

### 算子编译器模式

Inductor支持三种NPU算子编译器模式，通过`options={"npu_backend": "xxx"}`指定：

| 模式 | 使能方式 | 特点 |
|------|----------|------|
| Triton（默认） | `backend="inductor"` | 基于Triton-Ascend，灵活性强，支持自定义kernel |
| MLIR | `options={"npu_backend": "mlir"}` | 基于Torch-MLIR，编译速度快 |
| DVM | `options={"npu_backend": "dvm"}` | 基于DVM，适合特定算子融合场景 |

## Triton-Ascend模式

### 简介

Triton-Ascend是Inductor后端的默认算子编译器，基于Triton框架适配Ascend NPU平台。它能够自动生成高性能融合算子，支持灵活的kernel自定义。

### 使能方式

```python
# 默认即为Triton模式
compiled_model = torch.compile(model, backend="inductor")

# 显式指定
compiled_model = torch.compile(model, backend="inductor", options={"npu_backend": "triton"})
```

### 特点

- **灵活性高**：支持自定义Triton kernel编写
- **自动融合**：自动识别可融合的算子模式并生成融合kernel
- **动态形状**：支持动态输入形状
- **依赖**：需安装Triton-Ascend包

### 适用场景

- 通用训练和推理场景
- 需要自定义kernel的算子适配
- 模型中有大量可融合的逐元素操作

## MLIR模式

### 简介

MLIR模式基于Torch-MLIR框架，将PyTorch模型转换为MLIR中间表示，再编译为NPU可执行的融合算子。相比Triton，MLIR模式编译速度更快。

### 使能方式

```python
compiled_model = torch.compile(
    model,
    backend="inductor",
    options={"npu_backend": "mlir"}
)
```

### 依赖安装

使用MLIR模式时需额外安装Torch-MLIR依赖包，可以在[Torch-MLIR归档地址](https://repo.oepkgs.net/ascend/pytorch/vllm/torch/)下载。

### 特点

- **编译速度快**：MLIR中间表示优化了编译流程
- **算子覆盖**：支持的算子范围可能与Triton有所不同
- **稳定性**：某些场景下可能比Triton更稳定

### 适用场景

- 编译时间成为瓶颈的场景
- Triton模式遇到兼容性问题的模型

## DVM模式

### 简介

DVM（Dynamic Virtual Machine）是另一种NPU算子编译器，基于图融合和模式匹配生成高效kernel。DVM通过FX图上的模式匹配和替换，实现算子融合和优化。

### 使能方式

```python
# 通过torch.compile使能
compiled_model = torch.compile(
    model,
    backend="inductor",
    options={"npu_backend": "dvm"}
)
```

### DVM Kernel装饰器

DVM还提供了直接的kernel装饰器，用于手动构建融合kernel：

```python
import npugraph_ex

@npugraph_ex.kernel(ktype="split", dyn_shape=False)
def my_fused_kernel(kobj):
    # 构建kernel对象
    # kobj.add_input(...)
    # kobj.add_output(...)
    pass

# 使用方式一：直接调用，返回输出张量
output = my_fused_kernel(input_tensor)

# 使用方式二：run方法，写入预分配的输出缓冲区
my_fused_kernel.run(input_tensor, output_buffer)
```

### Kernel类型

| ktype | 说明 |
|-------|------|
| split | 分割式kernel，适合多输出场景 |
| vector | 向量化kernel，适合逐元素操作 |
| mix | 混合kernel，结合多种策略 |
| spec | 特殊化kernel，针对特定场景优化 |

### 动态形状支持

DVM支持动态形状，通过`dyn_shape=True`启用：

```python
@npugraph_ex.kernel(ktype="split", dyn_shape=True)
def dynamic_kernel(kobj):
    # 支持动态输入形状
    pass
```

### 特点

- **图融合**：基于FX图的模式匹配和算子融合
- **模式替换**：支持自定义模式注册和替换
- **动态形状**：原生支持动态输入形状

### 适用场景

- 需要精细控制算子融合的场景
- 特定模型的性能优化
- 自定义算子模式匹配

## 算子融合机制

Inductor通过以下策略实现算子融合：

1. **模式匹配**：识别可融合的算子组合（如`add + relu`、`matmul + bias + relu`）
2. **内存优化**：融合后的算子减少中间结果的内存读写
3. **自动调度**：优化算子执行顺序，最大化内存复用

## 动态形状支持

Inductor后端原生支持动态形状输入：

```python
# 启用动态形状
compiled_model = torch.compile(model, backend="inductor", dynamic=True)
```

> [!NOTE]
> 
> 动态形状会触发重新编译，增加首次执行开销。如果输入形状基本固定，建议关闭动态形状以获得更好的性能。

## 使用样例

```python
import torch
import torch_npu
import torch.nn as nn

# 1. 定义简单模型（如 MLP）
class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(128, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

# 2. 编译模型（核心一行）
model = SimpleMLP().npu()
compiled_model = torch.compile(
    model,
    backend="inductor",  # 指定后端为 Inductor
    mode="reduce-overhead"  # 优化策略：降低开销
)
# 如果需要指定算子编译器，加上选项options={"npu_backend":"mlir"/"dvm"}

# 3. 正常训练/推理（使用方式与原始模型完全一致）
optimizer = torch.optim.Adam(compiled_model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

x = torch.randn(32, 128).npu()  # 输入张量（batch_size=32）
y = torch.randint(0, 10, (32,)).npu()


for _ in range(100):  # 迭代训练

    output = compiled_model(x)
    loss = criterion(output, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

```

## 性能调优建议

1. **使用reduce-overhead模式**：对于小批量场景，`mode="reduce-overhead"`可减少CPU端开销
2. **固定输入形状**：如果可能，固定输入形状避免重新编译
3. **选择合适的算子编译器**：根据模型特点尝试Triton/MLIR/DVM三种模式
4. **启用autotune**：Inductor会自动搜索最优配置，首次编译可能较慢但运行更快
5. **检查图break**：使用`TORCH_LOGS=graph_breaks`查看是否有不必要的图break

## 相关文档

- [PyTorch编译模式](./pytorch_compilation_mode.md) — torch.compile接口使用指南
- [NPUGraph](./pytorch_npugraph_desc.md) — 另一种图模式后端
- [Triton-Ascend官方仓库](https://gitcode.com/Ascend/triton-ascend)
- [Torch-MLIR官方仓库](https://github.com/llvm/torch-mlir)
- [DVM官方仓库](https://gitcode.com/mindspore/dvm/tree/master)
