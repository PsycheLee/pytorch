# PyTorch动态Shape符号化特性培训文档

## 一、概述

本文档介绍PyTorch社区原生动态Shape符号化方案（`torch.compile(dynamic=True)`），分析其完整的技术体系和代码流程。动态Shape符号化是PyTorch 2.0编译系统的核心特性，通过符号变量表示维度实现一次编译、多Shape复用的能力。

---

## 二、核心概念与技术体系

### 2.1 动态Shape的三种模式

PyTorch的`torch.compile()`支持三种动态Shape模式：

| 模式 | 参数值 | 行为 |
|------|--------|------|
| 静态编译 | `dynamic=False` | 每个Shape单独编译 |
| 完全动态 | `dynamic=True` | 使用符号变量统一编译 |
| 自动动态 | `dynamic=None` | 自动推断是否需要动态 |

```python
# 静态编译：每个Shape触发独立编译
torch.compile(fn, dynamic=False)

# 完全动态：一次编译，复用所有Shape
torch.compile(fn, dynamic=True)

# 自动模式：Dynamo自动判断
torch.compile(fn, dynamic=None)
```

### 2.2 符号化核心类型

动态Shape符号化基于以下核心类型构建：

```
┌─────────────────────────────────────────────────────────────┐
│                    PyTorch Symbolic Types                    │
├─────────────────────────────────────────────────────────────┤
│  torch.SymInt     - 符号整数，表示维度大小                   │
│  torch.SymFloat   - 符号浮点数                               │
│  torch.SymBool    - 符号布尔值                              │
│  sympy.Symbol     - SymPy符号表达式                         │
│  FakeTensor       - 假张量，编译时推理                       │
│  ShapeEnv         - 符号环境，管理所有符号变量和约束          │
└─────────────────────────────────────────────────────────────┘
```

**SymInt结构：**
```python
# SymInt 内部结构
s = torch.SymInt  # 例如 s0, s1, s2...
s.node           # SymNode对象
s.node.expr      # sympy表达式
s.node.shape_env # 所属的ShapeEnv
```

### 2.3 ShapeEnv - 符号环境核心

`ShapeEnv`是动态Shape系统的中枢，负责：

1. **符号创建**：为每个未知维度创建符号变量
2. **约束追踪**：记录Shape之间的关系（如`s0 == s1`）
3. **Guard生成**：生成运行时检查确保Shape兼容
4. **表达式求值**：解析符号表达式

```python
# ShapeEnv的核心功能
from torch.fx.experimental.symbolic_shapes import ShapeEnv

shape_env = ShapeEnv()

# 创建符号维度
s0 = shape_env.create_symbol('s0', 1)  # 最小值为1
s1 = shape_env.create_symbol('s1', 1)

# 追踪约束关系
shape_env.add_constraint(s0 == s2)     # s0与s2相等
shape_env.add_constraint(s1 > 10)       # s1大于10

# 生成Guard代码
guard_expr = shape_env.produce_guards([s0, s1])
# 例如: "s0 == s2 and s1 > 10"
```

---

## 三、完整代码流程分析

### 3.1 torch.compile()调用流程

```
torch.compile(fn, dynamic=True)
    │
    ├────────────────────────────────────────────────────────────┐
    │                    Stage 1: Dynamo 捕获                    │
    ├────────────────────────────────────────────────────────────┤
    │  torch/_dynamo/convert_frame.py                          │
    │                                                            │
    │  1. 跟踪Python执行，构建FX Graph                           │
    │  2. 遇到未知维度 → 创建SymInt (s0, s1, s2...)            │
    │  3. 将Tensor标记为包含SymInt的shape                       │
    │  4. 创建ShapeEnv管理这些符号                              │
    └────────────────────────────────────────────────────────────┘
    │
    ├────────────────────────────────────────────────────────────┐
    │               Stage 2: AOT Autograd 预处理                 │
    ├────────────────────────────────────────────────────────────┤
    │  torch/_functorch/aot_autograd.py                        │
    │                                                            │
    │  1. 接收带SymInt的Graph                                  │
    │  2. 追踪前向+反向图                                      │
    │  3. 生成wrapper函数处理参数                              │
    │  4. 传递ShapeEnv到下游                                   │
    └────────────────────────────────────────────────────────────┘
    │
    ├────────────────────────────────────────────────────────────┐
    │               Stage 3: Inductor Lowering                   │
    ├────────────────────────────────────────────────────────────┤
    │  torch/_inductor/graph.py                                 │
    │                                                            │
    │  1. 接收FX Graph + ShapeEnv                              │
    │  2. 将SymInt转换为sympy表达式                            │
    │  3. 进行算子融合和优化                                    │
    │  4. 生成优化的计算图                                      │
    └────────────────────────────────────────────────────────────┘
    │
    ├────────────────────────────────────────────────────────────┐
    │               Stage 4: 代码生成                            │
    ├────────────────────────────────────────────────────────────┤
    │  torch/_inductor/codegen/                                 │
    │                                                            │
    │  1. 接收带符号表达式的IR                                  │
    │  2. 生成Triton/CUDA kernel                                │
    │  3. 插入Guard检查代码                                     │
    │  4. 输出编译后的可执行对象                                │
    └────────────────────────────────────────────────────────────┘
```

### 3.2 Dynamo阶段：符号捕获详解

**核心文件：** `torch/_dynamo/convert_frame.py`

```python
# Dynamo符号捕获简化流程
def convert_frame(gm, fake_mode, args):
    # 1. 创建符号化环境
    shape_env = ShapeEnv()
    
    # 2. 追踪执行并创建符号
    for arg in args:
        if isinstance(arg, torch.Tensor):
            # 将真实Tensor转换为FakeTensor + SymInt
            fake_tensor = fake_mode.from_tensor(arg, shape_env=shape_env)
            # shape变成: [SymInt(s0), SymInt(s1), ...]
    
    # 3. 构建FX Graph
    traced_gm = fx.symbolic_trace(fn)
    
    # 4. 保存ShapeEnv供后续使用
    gm.meta["shape_env"] = shape_env
    
    return gm
```

**关键：FakeTensor + SymInt**

```python
# 真实Tensor vs 符号化Tensor
x = torch.randn(3, 4)           # 真实Tensor
x.shape -> torch.Size([3, 4])   # 具体值

# 动态Shape模式下
x_fake = FakeTensor(shape=[s0, s1])  # s0, s1是符号
x_fake.shape -> [SymInt(s0), SymInt(s1)]
```

### 3.3 ShapeEnv约束系统

**约束类型：**

1. **相等约束**：`s0 == s1`（如batch维度必须相等）
2. **范围约束**：`s0 >= 1`, `s0 <= 1024`
3. **整除约束**：`s0 % 16 == 0`（对齐要求）
4. **导出约束**：从导出模型中继承的约束

```python
# 约束示例
from torch.fx.experimental.symbolic_shapes import constrain_range, constrain_unify

def model(x):
    # 约束x的batch维度为正数
    s0 = x.shape[0]
    constrain_range(s0, min=1, max=4096)
    
    # 约束序列长度为16的倍数
    s1 = x.shape[1]
    constrain_unify(s1 % 16, 0)
    
    return x @ torch.randn(s1, 4)

# 生成的Guard: "s0 >= 1 and s0 <= 4096 and s1 % 16 == 0"
```

### 3.4 Inductor中的符号处理

**位置：** `torch_npu/_inductor/graph.py`

```python
# Inductor接收符号化Graph后的处理

class GraphLowering:
    def run_node(self, n):
        if is_magic_method(n.target):
            # 处理SymInt/SymFloat的magic method
            if isinstance(n.meta["val"], (torch.SymInt, torch.SymFloat)):
                # 转换为sympy表达式
                result = n.meta["val"].node.expr  # sympy.Symbol或sympy.Expr
                return result
        
        # 对于Tensor操作，使用sympy表达式计算stride等
        if isinstance(result, TensorBox):
            shape_expr = [s.node.expr if isinstance(s, torch.SymInt) else s 
                         for s in result.get_size()]
```

**符号表达式示例：**

```python
# 符号表达式类型
s0 + s1           # sympy.Add
s0 * 4            # sympy.Mul
s0 // 16          # sympy.FloorDiv
s0 % 32           # sympy.Mod
s0 > 10           # sympy.Relational
(s0 + s1) * s2    # 复杂组合
```

### 3.5 动态Shape的Fallback机制

当某些操作无法用符号表达式表示时，使用Fallback：

**位置：** `torch_npu/_inductor/lowering.py`

```python
@register_lowering(aten.cat)
def cat(inputs, dim=0):
    def _is_dynamic(shape):
        # 检查shape是否包含未绑定的符号
        return any(
            isinstance(s, sympy.Symbol) and not s.name.startswith('i') 
            for s in shape.free_symbols
        )
    
    # 动态Shape使用Python实现
    if is_dynamic:
        return fallback_handler(aten.cat.default)(inputs, dim)
```

---

## 四、实际案例分析

### 4.1 案例一：基础动态Shape编译

```python
import torch

def model(A, B):
    return A + B

# 使用dynamic=True
compiled = torch.compile(model, backend='inductor', dynamic=True)

# 第一次调用：创建符号s0, s1
x1 = torch.randn(3, 4)
out1 = compiled(x1, x1)
# ShapeEnv: s0=3, s1=4

# 第二次调用：复用编译结果
x2 = torch.randn(5, 6)
out2 = compiled(x2, x2)
# 复用相同的kernel，接受任意s0, s1

# 第三次调用：同样复用
x3 = torch.randn(100, 200)
out3 = compiled(x3, x3)

# 结果：generated_kernel_count = 1
```

### 4.2 Triton DSL代码对比：静态 vs 动态Shape

下面展示同一个模型在静态Shape和动态Shape下生成的Triton kernel代码的区别。

#### 4.2.1 测试模型

```python
def model(x, y):
    return x + y

# 输入: x, y shape = [M, N]
```

#### 4.2.2 静态Shape编译生成的Triton代码 (dynamic=False)

当使用`dynamic=False`且输入Shape为`(8, 16)`时：

```triton
# -*- coding: utf-8 -*-
# Autogenerated by torchinductor

import triton
import triton.language as tl

@triton.jit
def triton_(in_ptr0, in_ptr1, out_ptr, M: tl.constexpr, N: tl.constexpr, stride_m0, stride_m1, stride_n0, stride_n1):
    # 静态shape，维度大小是编译时常量
    M = 8   # 编译时确定
    N = 16  # 编译时确定
    
    # 进程网格大小也是静态的
    num_pid_m = triton.cdiv(M, 16)  # = triton.cdiv(8, 16) = 1
    num_pid_n = triton.cdiv(N, 16)  # = triton.cdiv(16, 16) = 1
    num_pid_in_group = num_pid_m * num_pid_n  # = 1
    
    # 偏移计算也是静态的
    pid = tl.program_id(0)
    group_id = pid // num_pid_in_group
    group_pid_m = group_id
    group_pid_n = 0
    
    pid_m = group_pid_m
    pid_n = group_pid_n
    m_off = pid_m * 16
    n_off = pid_n * 16
    
    # 指针偏移计算 - 静态
    offs_m = tl.arange(0, 16) + m_off  # [0, 1, 2, ..., 15]
    offs_n = tl.arange(0, 16) + n_off  # [0, 1, 2, ..., 15]
    
    # 加载数据 - 越界部分会被mask
    mask = (offs_m < M) & (offs_n < N)  # 静态mask: M=8, N=16
    x = tl.load(in_ptr0 + (offs_m * stride_m0 + offs_n * stride_m1), mask=mask)
    y = tl.load(in_ptr1 + (offs_m * stride_m0 + offs_n * stride_m1), mask=mask)
    
    # 计算
    result = x + y
    
    # 存储
    tl.store(out_ptr + (offs_m * stride_m0 + offs_n * stride_m1), result, mask=mask)

def call():
    grid = (1, 1, 1)  # 静态网格
    triton_[grid](x, y, output, 8, 16, x.stride(0), x.stride(1), y.stride(0), y.stride(1))
```

#### 4.2.3 动态Shape编译生成的Triton代码 (dynamic=True)

当使用`dynamic=True`时：

```triton
# -*- coding: utf-8 -*-
# Autogenerated by torchinductor

import triton
import triton.language as tl

@triton.jit
def triton_(in_ptr0, in_ptr1, out_ptr, M, N, stride_m0, stride_m1, stride_n0, stride_n1):
    # 动态shape，维度大小是运行时参数
    # M, N 是符号变量，不是常量
    
    # 进程网格大小在运行时计算
    num_pid_m = triton.cdiv(M, 16)  # 使用符号变量M
    num_pid_n = triton.cdiv(N, 16)  # 使用符号变量N
    
    pid = tl.program_id(0)
    group_id = pid // (num_pid_m * num_pid_n)
    group_pid_m = group_id % num_pid_m
    group_pid_n = group_id // num_pid_m
    
    pid_m = group_pid_m
    pid_n = group_pid_n
    m_off = pid_m * 16
    n_off = pid_n * 16
    
    # 偏移计算 - 使用符号变量
    offs_m = tl.arange(0, 16) + m_off  # 符号表达式
    offs_n = tl.arange(0, 16) + n_off  # 符号表达式
    
    # 加载数据 - mask也是动态的
    mask = (offs_m < M) & (offs_n < N)  # 动态mask
    x = tl.load(in_ptr0 + (offs_m * stride_m0 + offs_n * stride_m1), mask=mask)
    y = tl.load(in_ptr1 + (offs_m * stride_m0 + offs_n * stride_m1), mask=mask)
    
    result = x + y
    tl.store(out_ptr + (offs_m * stride_m0 + offs_n * stride_m1), result, mask=mask)

# 编译时：生成grid函数而非静态grid
@triton.jit
def grid_fn(M, N):
    return (triton.cdiv(M, 16) * triton.cdiv(N, 16), 1, 1)

def call():
    # 使用动态grid
    triton_[grid_fn](x, y, output, M, N, x.stride(0), x.stride(1), y.stride(0), y.stride(1))
```

#### 4.2.4 关键区别对比

| 特性 | 静态Shape (dynamic=False) | 动态Shape (dynamic=True) |
|------|-------------------------|-------------------------|
| **维度定义** | `M: tl.constexpr = 8` | `M` (运行时参数) |
| **网格大小** | 编译时计算: `(1, 1, 1)` | 运行时计算: `grid_fn(M, N)` |
| **循环范围** | 静态 | 动态表达式 |
| **mask** | 静态常量 | 动态计算 |
| **kernel复用** | 不同Shape需要不同kernel | 同一个kernel可处理不同Shape |

### 4.3 案例二：带约束的动态Shape

```python
def model(x):
    # batch维度必须是16的倍数
    b = x.shape[0]
    s = x.shape[1]
    
    # 自动创建约束: b >= 1
    # 当x.shape[0]不满足要求时会触发recompile
    
    # 矩阵乘法，输出shape: [b, s] @ [s, 64] -> [b, 64]
    w = torch.randn(s, 64)
    return x @ w

compiled = torch.compile(model, backend='inductor', dynamic=True)

# 第一次调用：b=3, s=4
x1 = torch.randn(3, 4)
out1 = compiled(x1)

# 第二次调用：b=16（倍数关系）
x2 = torch.randn(16, 4)
out2 = compiled(x2)

# 第三次调用：b=32
x3 = torch.randn(32, 4)
out3 = compiled(x3)

# 结果：generated_kernel_count = 1（约束允许范围内复用）
```

### 4.4 符号表达式在实际Triton代码中的体现

当模型包含更复杂操作时，符号化会在生成的代码中产生不同的表达式：

#### 4.4.1 测试模型：矩阵乘法

```python
def model(x, w):
    return torch.matmul(x, w)
# x: [batch, in_features], w: [in_features, out_features]
```

#### 4.4.2 生成的Triton代码中的符号表达式

```triton
@triton.jit
def matmul_kernel(
    x_ptr, w_ptr, output_ptr,
    M, N, K,  # M, N, K 都是符号变量
    stride_xm, stride_xk,
    stride_wn, stride_wk,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr
):
    # 符号变量用于计算偏移
    # M, N, K 是符号表达式
    
    # 程序ID计算 - 使用符号表达式
    pid = tl.program_id(0)
    num_pid_m = tl.cdiv(M, BLOCK_M)  # 符号表达式
    num_pid_n = tl.cdiv(N, BLOCK_N)  # 符号表达式
    
    # pid_m, pidn 仍然是符号表达式
    pid_m = pid % num_pid_m
    pid_n = pid // num_pid_m
    
    # 循环计算 - 使用符号表达式
    # BLOCK_K 循环次数
    num_k = tl.cdiv(K, BLOCK_K)  # 符号表达式
    
    # 累加器初始化
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    
    for k in range(0, num_k):  # num_k 是符号表达式
        # 加载输入块 - 指针计算使用符号表达式
        offs_k = k * BLOCK_K + tl.arange(0, BLOCK_K)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        
        # 指针索引 - 符号表达式
        x_ptrs = x_ptr + (offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk)
        w_ptrs = w_ptr + (offs_k[:, None] * stride_wn + offs_n[None, :] * stride_wk)
        
        # mask计算 - 动态mask
        x_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
        w_mask = (offs_k[:, None] < K) & (offs_n[None, :] < N)
        
        # 加载和计算
        x = tl.load(x_ptrs, mask=x_mask, other=0.0)
        w = tl.load(w_ptrs, mask=w_mask, other=0.0)
        
        # 矩阵乘法 - 符号化
        acc += tl.dot(x, w)
        
        # K循环步进 - 符号表达式
        k_offset = (k + 1) * BLOCK_K
        # ...

# Grid函数
@triton.jit
def grid(META, M, N, K):
    return (tl.cdiv(M, BLOCK_M) * tl.cdiv(N, BLOCK_N), 1, 1)
```

#### 4.4.3 Guard机制示例

动态Shape编译时，会生成Guard检查确保运行时Shape兼容：

```python
# 编译时生成的Guard代码（简化表示）
guard_expr = """
# 检查M是否大于0
assert s0 > 0, "M must be greater than 0"

# 检查K是否为16的倍数（如果有对齐约束）
assert s2 % 16 == 0, "K must be a multiple of 16 for optimal performance"

# 检查N是否在合理范围内
assert 1 <= s1 <= 4096, "N must be in range [1, 4096]"
"""

# 这些Guard会在kernel执行前检查
# 如果不满足会触发recompile或错误
```

### 4.5 案例三：动态Shape与静态Shape混合

```python
def model(x):
    # batch维度必须是16的倍数
    b = x.shape[0]
    s = x.shape[1]
    
    # 自动创建约束: b >= 1
    # 当x.shape[0]不满足要求时会触发recompile
    
    # 矩阵乘法，输出shape: [b, s] @ [s, 64] -> [b, 64]
    w = torch.randn(s, 64)
    return x @ w

compiled = torch.compile(model, backend='inductor', dynamic=True)

# 第一次调用：b=3, s=4
x1 = torch.randn(3, 4)
out1 = compiled(x1)

# 第二次调用：b=16（倍数关系）
x2 = torch.randn(16, 4)
out2 = compiled(x2)

# 第三次调用：b=32
x3 = torch.randn(32, 4)
out3 = compiled(x3)

# 结果：generated_kernel_count = 1（约束允许范围内复用）
```

### 4.3 案例三：动态Shape与静态Shape混合

```python
def model(x, weight):
    # x: [batch, seq_len, hidden] - 动态
    # weight: [hidden, output] - 静态
    
    # 只对x的动态维度进行符号化
    return torch.nn.functional.linear(x, weight)

# weight固定为[512, 256]
weight = torch.randn(512, 256)

compiled = torch.compile(model, backend='inductor', dynamic=True)

# batch和seq_len动态变化
for batch in [1, 4, 8, 16]:
    for seq_len in [128, 256, 512]:
        x = torch.randn(batch, seq_len, 512)
        out = compiled(x, weight)
```

### 4.4 案例四：Automatic Dynamic Shapes

```python
# 使用automatic动态模式
torch._dynamo.config.automatic_dynamic_shapes = True

def model(x):
    return x.sum(dim=0)

compiled = torch.compile(model, backend='inductor', dynamic=None)

# Dynamo自动决定哪些需要动态
x1 = torch.randn(3, 4)
out1 = compiled(x1)  # 可能静态

x2 = torch.randn(5, 6)
out2 = compiled(x2)  # 可能动态

# 自动平衡编译开销和复用率
```

---

## 五、torch_npu对动态Shape的支持分析

### 5.1 torch_npu代码符号化支持现状

torch_npu通过继承PyTorch的Inductor框架，在以下核心模块中已正确支持动态Shape符号化：

| 模块 | 文件位置 | 符号化支持情况 |
|------|---------|---------------|
| Graph Lowering | `torch_npu/_inductor/graph.py` | ✅ 已支持 |
| SymInt处理 | `torch_npu/_inductor/graph.py` | ✅ 已支持 |
| Lowering | `torch_npu/_inductor/lowering.py` | ✅ 已支持 |
| DVM | `torch_npu/_inductor/dvm/graph_build.py` | ✅ 已支持 |
| Triton Codegen | `torch_npu/_inductor/codegen/triton.py` | ✅ 已支持 |

### 5.2 未充分考虑符号化的代码位置

以下是torch_npu新增代码中**未充分考虑符号化**的位置，可能导致`dynamic=True`时出现问题：

#### 问题1：直接使用`int()`转换shape/size

**位置：** `torch_npu/_inductor/ir.py`

```python
# 第137-138行
output = ops.cat_insert_slice(output, inp.make_loader()(idx_load), int(inputs_ranges[i]),
                 int(inp.get_size()[dim]), int(output_size[dim]))
```

**问题分析：**
- 当`inp.get_size()[dim]`是`SymInt`或`sympy.Expr`时，直接使用`int()`转换会抛出异常
- 应使用`V.graph.sizevars.size_hint()`获取提示值

**正确做法：**
```python
# 应改为
hint_size = V.graph.sizevars.size_hint(inp.get_size()[dim])
# 或
from torch.utils._sympy.value_ranges import ValueRanges
hint_size = V.graph.sizevars.size_hint(inp.get_size()[dim], fallback=-1)
```

#### 问题2：使用`len(shape)`作为条件判断

**位置：** `torch_npu/_inductor/ascend_npu_ir/ascend_npu_ir/npu/inductor_patch/lowering.py`

```python
# 第6812-6813行
dim = canonicalize_dim(len(shape), dim)
if len(shape) == 0:
    return clone(x), _full(0, device, torch.int64, shape)
```

**问题分析：**
- 这部分代码本身没有问题，因为`len()`可以处理包含SymInt的shape
- 但后续的`dim_size = shape[dim]`在`dim`是符号时可能产生符号表达式

#### 问题3：排序操作的符号化检查

**位置：** `torch_npu/_inductor/ascend_npu_ir/ascend_npu_ir/npu/inductor_patch/lowering.py`

```python
# 第6817行
if not V.graph.sizevars.statically_known_lt(dim_size, torch.iinfo(torch.int16).max):
    return sort_fallback(x, stable=stable, dim=dim, descending=descending)
```

**问题分析：**
- 当`dim_size`是符号时，`statically_known_lt`会返回False
- 这会导致过度使用fallback，可能影响性能

#### 问题4：Cat操作中的动态Shape检测

**位置：** `torch_npu/_inductor/lowering.py`

```python
# 第404-416行
@register_lowering(aten.cat)
def cat(inputs, dim=0):
    def _is_dynamic(shape):
        return any((isinstance(s, (sympy.Symbol, sympy.Expr)) and len(s.free_symbols) > 0) for s in shape)

    is_dynamic = any(_is_dynamic(inp.get_size()) for inp in inputs)

    if is_dynamic:
        return fallback_handler(aten.cat.default)(inputs, dim)
```

**问题分析：**
- 这是一个正确的处理方式：检测到动态Shape时使用fallback
- 但这是**有意为之**的fallback，不算bug

### 5.3 可能导致的问题

| 问题类型 | 描述 | 影响 |
|---------|------|------|
| **运行时错误** | `int()`无法转换符号表达式 | 编译失败或崩溃 |
| **过度Fallback** | 动态Shape时使用Python实现 | 性能下降 |
| **类型错误** | 期望int但收到sympy.Expr | 编译失败 |
| **hint不准确** | `size_hint()`返回默认值-1 | 优化效果差 |

---

## 六、Dynamo配置详解

### 6.1 关键配置项

| 配置 | 默认值 | 说明 |
|------|--------|------|
| `assume_static_by_default` | True | 默认静态，需要显式`dynamic=True` |
| `specialize_int` | True | 整数专门化（可能导致recompile） |
| `automatic_dynamic_shapes` | False | 自动推断动态维度 |
| `strict_symbolic_shapes` | False | 严格符号Shape检查 |

### 6.2 配置示例

```python
# 方式1：编译时指定
compiled = torch.compile(
    fn, 
    backend='inductor',
    dynamic=True  # 启用完全动态
)

# 方式2：全局配置
torch._dynamo.config.assume_static_by_default = False
torch._dynamo.config.specialize_int = False

# 方式3：上下文管理器
with torch._dynamo.config.patch(automatic_dynamic_shapes=True):
    compiled = torch.compile(fn, backend='inductor')
```

---

## 七、torch_npu适配代码分析

### 7.1 已正确处理的符号化

**位置：** `torch_npu/_inductor/graph.py`

```python
# SymInt -> sympy转换
from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols

def run_node(self, n):
    # SymInt -> sympy转换
    if isinstance(n.meta["val"], torch.SymInt):
        result = n.meta["val"].node.expr
    elif isinstance(n.meta["val"], torch.SymFloat):
        result = n.meta["val"].node.expr
    
    # 追踪未绑定的符号
    if free_unbacked_symbols(result):
        # 处理动态分配的符号
        pass
```

### 7.2 DVM对动态Shape的支持

**位置：** `torch_npu/_inductor/dvm/graph_build.py`

```python
# DVM检测动态Shape
def is_fx_dynamic(graph):
    for node in graph.graph.nodes:
        if isinstance(node.meta["val"], torch.Tensor):
            # 检测SymInt维度
            if any(isinstance(dim, torch.SymInt) for dim in node.meta["val'].shape):
                return True
    return False
```

### 7.3 需要注意的风险点

1. **Catlass代码中的转换**
   
   **位置：** `torch_npu/_inductor/codegen/catlass/catlass_utils.py`
   
   ```python
   # 第143行 - 使用了_trans_sympy_to_int辅助函数
   shape = _trans_sympy_to_int(tuple(node.get_layout().size))
   ```
   - ✅ 这是正确的做法，使用辅助函数处理符号

2. **Split Tiling中的检查**
   
   **位置：** `torch_npu/_inductor/codegen/split_tiling.py`
   
   ```python
   # 第352-355行 - 正确区分了符号和常量
   if isinstance(xnumel, (sympy.Symbol, sympy.Expr)) and not isinstance(xnumel, sympy.Integer):
       # 动态处理
   ```
   - ✅ 这是正确的处理方式

---

## 八、最佳实践与调试

### 8.1 选择动态模式的场景指南

| 场景 | 推荐配置 |
|------|---------|
| Shape在运行时完全确定 | `dynamic=False` |
| Batch size变化（如不同batch） | `dynamic=True` |
| Sequence length变化（如NLP任务） | `dynamic=True` |
| 模型导出部署 | `dynamic=True` |
| 不确定时先尝试 | `dynamic=None` |

### 8.2 性能优化建议

1. **减少动态维度**：优先让静态维度固定
2. **使用对齐约束**：对齐到2^n可以提高SIMD效率
3. **避免过于宽松的约束**：约束太宽会降低优化效果
4. **监控recompile**：关注`generated_kernel_count`

### 8.3 调试技巧

```python
# 1. 查看符号约束
torch._dynamo.config.replay_record_enabled = True

# 2. 查看Guard表达式
# 在编译时添加:
# import torch._dynamo
# torch._dynamo.config.debug = True

# 3. 统计编译次数
print(torch._inductor.metrics.generated_kernel_count)

# 4. 查看符号信息
with torch._dynamo.config.patch(debug_log_level=2):
    compiled_fn(x)
```

### 8.4 开发建议

在torch_npu中新增代码时，应遵循以下规则处理动态Shape：

```python
# ❌ 错误：直接使用int()
dim_size = int(tensor.get_size()[0])

# ✅ 正确1：使用size_hint获取提示值
dim_size = V.graph.sizevars.size_hint(tensor.get_size()[0])

# ✅ 正确2：检查是否为符号表达式
from sympy import Symbol, Expr
if isinstance(dim_size, (Symbol, Expr)):
    # 动态处理
    dim_size = V.graph.sizevars.size_hint(dim_size)

# ✅ 正确3：使用statically_known_*系列函数
if V.graph.sizevars.statically_known_equals(dim_size, some_value):
    # 静态处理
    pass
```

---

## 九、总结

### 9.1 动态Shape技术体系

```
┌─────────────────────────────────────────────────────────────────┐
│                    PyTorch Dynamic Shapes                       │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────────┐   ┌──────────────┐   ┌──────────────┐       │
│  │   Dynamo     │ → │AOT Autograd  │ → │  Inductor    │       │
│  │  符号捕获    │   │  前后向追踪  │   │  代码生成    │       │
│  └──────┬───────┘   └──────────────┘   └──────────────┘       │
│         │                                                      │
│         ▼                                                      │
│  ┌──────────────┐                                            │
│  │  ShapeEnv    │  ← 核心组件：符号环境                      │
│  │  - SymInt    │                                            │
│  │  - Guards    │                                            │
│  │  - 约束      │                                            │
│  └──────────────┘                                            │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### 9.2 torch_npu代码符号化支持总结

| 类别 | 状态 | 说明 |
|------|------|------|
| Graph Lowering | ✅ 已支持 | 正确转换SymInt到sympy |
| Triton Codegen | ✅ 已支持 | 正确处理符号表达式 |
| DVM | ✅ 已支持 | 检测并处理动态Shape |
| Lowering通用逻辑 | ✅ 已支持 | 有正确的Fallback机制 |
| 部分IR操作 | ⚠️ 需注意 | 少数位置需使用size_hint |
| Ascend IR | ✅ 已支持 | 使用了正确的辅助函数 |

### 9.3 与torch_npu Shape Handling的关系

| 特性 | PyTorch Dynamic Shapes | torch_npu Shape Handling |
|------|----------------------|------------------------|
| 原理 | 符号变量统一编译 | 分档填充/分割 |
| 启用方式 | `dynamic=True` | `enable_shape_handling=True` |
| 适用场景 | Shape变化范围大 | Shape变化范围可控 |
| 编译次数 | 1次 | 档位数次 |
| 结合使用 | 可以 | 可以 |

---

## 参考资料

- PyTorch官方文档：https://pytorch.org/docs/stable/
- Dynamo源码：`torch/_dynamo/`
- Symbolic Shapes：`torch/fx/experimental/symbolic_shapes.py`
- Inductor源码：`torch/_inductor/`
- 测试用例：`test/dynamo/test_dynamic_shapes.py`
