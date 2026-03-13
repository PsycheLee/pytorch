# 多组符号化功能 (Multi-Group Symbolic)

## 1. 需求分析

### 1.1 背景问题

在 PyTorch 使用 `torch.compile` 进行动态 Shape 编译时，默认行为会将相同计算图但不同输入 Shape 的情况合并编译，利用符号变量（symbolic variable）实现一次编译多次运行。然而，这种方式可能导致以下问题：

- **Tiling 策略不优**：编译器基于符号推导的 Shape 进行 Tiling 优化时，可能选择保守策略，导致性能未达最优
- **特定 Shape 性能不达标**：某些特定 Shape（如 128, 512, 1024 等）有更优的 Tiling 策略，但动态 Shape 无法充分利用

### 1.2 核心需求

1. **Bucket 划分**：将不同的输入 Shape 划分到不同的 Bucket（如 `[128, 512, 1024]`）
2. **触发重编译**：不同 Bucket 的输入应触发不同的编译，生成对应的优化 kernel
3. **Guard 约束注入**：通过注入 Guard 约束，强制 Dynamo 为不同 Bucket 生成不同的编译结果
4. **Hint 调整**：在编译时调整 size_hint 值，影响 Tiling 策略的选择

---

## 2. 功能概述

### 2.1 功能简介

该功能通过 Monkey Patch `ShapeEnv.size_hint` 方法，在 PyTorch 动态 Shape 编译过程中实现以下能力：

1. **Bucket 管理**：维护一组有序的边界值（buckets），用于划分输入 Shape
2. **Bucket ID 计算**：根据输入 Tensor 的 Shape 计算对应的 Bucket ID
3. **Guard 注入**：在 Symbol 推理过程中注入 `<= boundary` 的 Guard 约束
4. **Hint 调整**：将实际的 size_hint 值映射到 Bucket 对应的优化值

### 2.2 工作流程

```
+------------------------------------------------------------------+
|                    torch.compile() 调用                           |
+-----------------------------+-------------------------------------+
                              |
                              v
+------------------------------------------------------------------+
|               new_apply_options (shaping_buckets)                |
|  - 设置 buckets                                                  |
|  - patch_inductor_size_hints()                                   |
+-----------------------------+-------------------------------------+
                              |
                              v
+------------------------------------------------------------------+
|                    new_call (model, inputs)                      |
|  - 计算 bucket_id                                                |
|  - 如果 bucket 切换，设置 _current_bucket_id                    |
+-----------------------------+-------------------------------------+
                              |
                              v
+------------------------------------------------------------------+
|               ShapeEnv.size_hint (patched)                       |
|  1. 调用原始 size_hint 获取结果                                   |
|  2. 根据 bucket_id 计算 boundary                                  |
|  3. 注入 Guard: sym <= boundary                                  |
|  4. 返回调整后的 hint (bucket // 2)                               |
+-----------------------------+-------------------------------------+
                              |
                              v
+------------------------------------------------------------------+
|                     触发重新编译                                  |
|  - Guard 约束导致不同的 bucket 走不同的编译路径                   |
|  - 生成针对特定 bucket 优化的 kernel                              |
+------------------------------------------------------------------+
```

---

## 3. 实现设计

### 3.1 核心类设计

#### NPUSizeHintBuckets 类

```python
class NPUSizeHintBuckets:
    """管理 NPU 的档位（Bucket）配置"""

    _buckets: List[int]                    # 有序的 bucket 边界列表
    _current_bucket_id: Optional[str]       # 当前 bucket ID
    _is_patched: bool                       # patch 标记
    _in_guard_injection: bool               # 防止递归标记
```

#### 类方法设计

| 方法 | 功能 | 输入 | 输出 |
|------|------|------|------|
| `set_buckets(buckets)` | 设置 bucket 边界 | `List[int]` | `None` |
| `get_buckets()` | 获取 bucket 边界 | - | `List[int]` |
| `get_hint(real_val)` | 获取 bucket 对应的 hint 值 | `int` | `int` |
| `get_boundary(val)` | 获取 bucket 边界值 | `int` | `int` 或 `"dyn"` |
| `get_bucket_index(val)` | 获取 bucket 索引 | `int` | `int` |
| `compute_bucket_id(shapes)` | 计算 bucket ID | `List[Shape]` | `str` 或 `None` |
| `set_current_bucket_id(id)` | 设置当前 bucket ID | `str` | `None` |
| `get_current_bucket_id()` | 获取当前 bucket ID | - | `str` 或 `None` |

### 3.2 UML 类图

```
+----------------------------------------------------------------------+
|                        NPUSizeHintBuckets                            |
+----------------------------------------------------------------------+
| - _buckets: List[int] = []                                          |
| - _current_bucket_id: Optional[str] = None                          |
| - _is_patched: bool = False                                         |
| - _in_guard_injection: bool = False                                |
+----------------------------------------------------------------------+
| + set_buckets(buckets: List[int]): None                             |
| + get_buckets(): List[int]                                          |
| + get_hint(real_val: int): int                                      |
| + get_boundary(val: int): int | "dyn"                               |
| + get_bucket_index(real_val: int): int                              |
| + compute_bucket_id(shapes: List[Shape]): str | None               |
| + set_current_bucket_id(bucket_id: str): None                      |
| + get_current_bucket_id(): str | None                              |
+----------------------------------------------------------------------+
                                |
                                | uses
                                v
+----------------------------------------------------------------------+
|                     ShapeEnv (PyTorch)                              |
+----------------------------------------------------------------------+
| - size_hint(expr, *args, **kwargs)                                  |
| - evaluate_expr(expr)                                               |
+----------------------------------------------------------------------+
                    ^                    ^
                    | patches            | monitors
+--------------------+                    +----------------------+
|                    | npu_size_hint_proxy |                      |
|                    | (monkey patched)    |                      |
|                    +---------------------+                      |
+------------------------------------------------------------------+
```

### 3.3 关键代码路径

#### Patch 注入点

```python
# torch_npu/_inductor/size_hint_buckets.py
def patch_inductor_size_hints():
    """Patch ShapeEnv.size_hint 来注入档位逻辑"""
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    _original_size_hint = ShapeEnv.size_hint

    @functools.wraps(_original_size_hint)
    def npu_size_hint_proxy(self, expr, *args, **kwargs):
        result = _original_size_hint(self, expr, *args, **kwargs)

        # 1. 获取 bucket_id
        bucket_id = NPUSizeHintBuckets.get_current_bucket_id()

        # 2. 计算调整后的 hint
        hint = NPUSizeHintBuckets.get_hint(int_result)

        # 3. 注入 Guard 约束
        guard_expr = sympy.Le(sym, boundary)
        self.evaluate_expr(guard_expr)

        # 4. 返回调整后的 hint
        return sympy.Integer(hint)

    ShapeEnv.size_hint = npu_size_hint_proxy
```

#### 调用入口

```python
# torch_npu/utils/_dynamo.py
def new_apply_options(options):
    if options is not None and "shaping_buckets" in options:
        buckets = options.get("shaping_buckets")
        NPUSizeHintBuckets.set_buckets(buckets)
        patch_inductor_size_hints()
```

### 3.4 Bucket 映射规则

| 实际值 | Bucket 边界 | Hint 值 | Guard 约束 |
|--------|-------------|---------|------------|
| 32     | 128         | 64      | s0 <= 128  |
| 64     | 128         | 64      | s0 <= 128  |
| 127    | 128         | 64      | s0 <= 128  |
| 128    | 512         | 256     | s0 <= 512  |
| 200    | 512         | 256     | s0 <= 512  |
| 511    | 512         | 256     | s0 <= 512  |
| 512    | 1024        | 512     | s0 <= 1024 |
| 800    | 1024        | 512     | s0 <= 1024 |
| 1024   | 1024        | 512     | s0 <= 1024 |

---

## 4. 用户接口设计

### 4.1 接口方式

#### 方式一：torch.compile options 参数（推荐）

```python
import torch

def model_fn(A, B):
    return A + B

# 定义 bucket 边界
buckets = [128, 512, 1024]

# 使用 shaping_buckets 选项
compiled_fn = torch.compile(
    model_fn,
    backend='inductor',
    dynamic=True,
    options={"shaping_buckets": buckets}
)

# 不同 shape 触发不同编译
A1 = torch.randn(32, 128)
B1 = torch.randn(32, 128)
out1 = compiled_fn(A1, B1)  # bucket 0: s0 <= 128

A2 = torch.randn(200, 512)
B2 = torch.randn(200, 512)
out2 = compiled_fn(A2, B2)  # bucket 1: s0 <= 512

A3 = torch.randn(800, 1024)
B3 = torch.randn(800, 1024)
out3 = compiled_fn(A3, B3)  # bucket 2: s0 <= 1024
```

#### 方式二：环境变量

```bash
export TORCHINDUCTOR_SHAPING_BUCKETS=128,512,1024
```

### 4.2 接口参数

| 参数名 | 类型 | 必填 | 默认值 | 说明 |
|--------|------|------|--------|------|
| `shaping_buckets` | `List[int]` | 否 | `[]` | 有序的 bucket 边界列表 |

### 4.3 返回值

- 返回编译后的函数，与普通 `torch.compile` 返回值一致

---

## 5. DFX 分析

### 5.1 Debuggability（可调试性）

| 特性 | 说明 | 实现方式 |
|------|------|----------|
| 日志输出 | Guard 注入日志 | `logger.debug(f"Injecting Guard: {sym} <= {boundary}")` |
| 状态查询 | 暴露 `_is_patched`, `_in_guard_injection` 等状态 | 类属性直接访问 |
| 环境变量 | 支持从环境变量初始化 | `TORCHINDUCTOR_SHAPING_BUCKETS` |

### 5.2 Performance（性能影响）

| 场景 | 影响 | 说明 |
|------|------|------|
| 未启用功能 | 无影响 | 只有设置 `shaping_buckets` 才触发 patch |
| 启用功能 | 轻微开销 | Guard 注入和 hint 计算开销极小 |
| 编译次数 | 增加 | 不同 bucket 触发多次编译，换取更优 Tiling |

### 5.3 Compatibility（兼容性）

| 特性 | 说明 |
|------|------|
| PyTorch 版本 | 需要支持 `ShapeEnv` 和 `torch.compile` |
| Backend | 仅针对 Inductor backend |
| dynamic 参数 | 仅在 `dynamic=True` 时有意义 |

### 5.4 Security（安全性）

| 特性 | 说明 |
|------|------|
| 代码注入 | 无外部代码注入，仅修改内存中对象 |
| 数据安全 | 仅处理 Shape 元数据，不涉及用户数据 |

### 5.5 Limitations（限制）

1. **整数 Shape 限制**：仅对整数类型的 Shape 维度生效
2. **符号变量命名**：依赖符号变量以 `s` 开头（`sym.name.startswith('s')`）
3. **单次 patch**：`_is_patched` 标记确保只 patch 一次，多次调用无效
4. **递归防护**：`_in_guard_injection` 防止 Guard 注入过程中的无限递归

---

## 6. 相关文件

| 文件路径 | 说明 |
|----------|------|
| `torch_npu/_inductor/size_hint_buckets.py` | 核心实现：NPUSizeHintBuckets 类和 patch 函数 |
| `torch_npu/utils/_dynamo.py` | 调用入口：集成到 torch.compile 流程 |
| `test/_inductor/test_size_hint_buckets.py` | 单元测试 |

---

## 7. 版本信息

- **Commit ID**: 9c93f3c8551a4ad5a10db19f5f027427df93317b
- **Author**: rain-666
- **Date**: 2026-03-05
- **Description**: 多组符号化功能
