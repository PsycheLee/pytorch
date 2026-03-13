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

### 1.3 需求描述

#### 1.3.1 功能性需求

| 需求 ID | 需求描述 | 优先级 |
|---------|----------|--------|
| FR-001 | 系统应支持通过 `torch.compile` 的 `options` 参数传入 `shaping_buckets` 列表，定义 Bucket 边界值 | 高 |
| FR-002 | 系统应支持通过环境变量 `TORCHINDUCTOR_SHAPING_BUCKETS` 定义 Bucket 边界值 | 高 |
| FR-003 | 系统应根据输入 Tensor 的实际 Shape，计算对应的 Bucket ID | 高 |
| FR-004 | 当输入 Shape 对应的 Bucket 发生变化时，系统应触发重新编译 | 高 |
| FR-005 | 系统应在 Shape 推理过程中注入 Guard 约束，强制区分不同 Bucket | 高 |
| FR-006 | 系统应调整 size_hint 返回值，影响 Tiling 策略选择 | 高 |
| FR-007 | 系统应支持多维 Tensor 的 Bucket 计算 | 中 |

#### 1.3.2 非功能性需求

| 需求 ID | 需求描述 | 优先级 |
|---------|----------|--------|
| NFR-001 | 未启用功能时，不应对现有编译流程产生任何影响 | 高 |
| NFR-002 | 功能启用后，额外开销应控制在可接受范围内 | 中 |
| NFR-003 | 应防止 Guard 注入过程中的无限递归 | 高 |
| NFR-004 | Patch 操作应只执行一次，避免重复 patch | 高 |

---

## 2. 用例描述

### 2.1 用例概述

| 用例名称 | 多组符号化编译 |
|----------|---------------|
| 用例编号 | UC-MGS-001 |
| 简要说明 | 通过定义 Bucket 边界，使不同输入 Shape 触发不同的编译，生成针对特定 Shape 优化的 kernel |

### 2.2 用例详情

#### 2.2.1 Actor（参与者）

| Actor | 描述 |
|-------|------|
| 开发者/用户 | 使用 PyTorch Inductor 进行模型编译的开发者 |

#### 2.2.2 前置条件（Preconditions）

| 序号 | 前置条件描述 |
|------|--------------|
| 1 | 环境中已安装 torch_npu 包 |
| 2 | NPU 设备可用 |
| 3 | PyTorch 版本支持 `torch.compile` 和 Inductor backend |
| 4 | 用户代码已正确导入 torch 和 torch_npu 模块 |

#### 2.2.3 最小保证（Minimum Guarantee）

| 序号 | 最小保证描述 |
|------|--------------|
| 1 | 即使 Bucket 功能异常，编译流程仍能正常完成（降级为普通动态 Shape 编译） |
| 2 | 功能异常时不影响模型计算正确性 |

#### 2.2.4 成功保证（Success Guarantee）

| 序号 | 成功保证描述 |
|------|--------------|
| 1 | 不同 Bucket 的输入 Shape 触发不同的编译，生成不同的 kernel |
| 2 | Guard 约束正确注入，使得 Dynamo 能够区分不同 Bucket |
| 3 | size_hint 返回调整后的值，影响 Tiling 策略 |
| 4 | 编译结果在功能上与原始模型一致 |

#### 2.2.5 触发事件（Trigger Event）

| 序号 | 触发事件描述 |
|------|--------------|
| 1 | 用户调用 `torch.compile` 并设置 `options={"shaping_buckets": [128, 512, 1024]}` |
| 2 | 或用户设置环境变量 `TORCHINDUCTOR_SHAPING_BUCKETS=128,512,1024` 后调用 `torch.compile` |

#### 2.2.6 主成功场景（Main Success Scenario）

```
┌─────────────────────────────────────────────────────────────────┐
│ 步骤 1: 用户定义 Bucket 边界                                    │
│   - 通过 options 参数: options={"shaping_buckets": [128, 512, 1024]} │
│   - 或通过环境变量: TORCHINDUCTOR_SHAPING_BUCKETS=128,512,1024 │
└─────────────────────────────┬───────────────────────────────────┘
                              │
                              v
┌─────────────────────────────────────────────────────────────────┐
│ 步骤 2: 调用 torch.compile                                      │
│   - backend='inductor'                                         │
│   - dynamic=True                                               │
│   - options 中包含 shaping_buckets                             │
└─────────────────────────────┬───────────────────────────────────┘
                              │
                              v
┌─────────────────────────────────────────────────────────────────┐
│ 步骤 3: new_apply_options 处理 buckets                          │
│   - NPUSizeHintBuckets.set_buckets(buckets)                    │
│   - patch_inductor_size_hints()                                 │
└─────────────────────────────┬───────────────────────────────────┘
                              │
                              v
┌─────────────────────────────────────────────────────────────────┐
│ 步骤 4: 首次调用编译后的函数                                     │
│   - 输入 Shape: (32, 128)                                      │
│   - 计算 bucket_id: "0_1" (32 in bucket 0, 128 in bucket 1)   │
│   - 设置当前 bucket_id                                          │
└─────────────────────────────┬───────────────────────────────────┘
                              │
                              v
┌─────────────────────────────────────────────────────────────────┐
│ 步骤 5: ShapeEnv.size_hint 被调用                              │
│   - 获取原始 hint 值                                            │
│   - 计算 boundary: 128 (因为 32 <= 128)                        │
│   - 注入 Guard: s0 <= 128                                      │
│   - 返回调整后的 hint: 64 (128 // 2)                           │
└─────────────────────────────┬───────────────────────────────────┘
                              │
                              v
┌─────────────────────────────────────────────────────────────────┐
│ 步骤 6: 触发第一次编译                                          │
│   - 生成针对 bucket 0 优化的 kernel                             │
└─────────────────────────────┬───────────────────────────────────┘
                              │
                              v
┌─────────────────────────────────────────────────────────────────┐
│ 步骤 7: 再次调用编译后的函数（不同 Bucket）                     │
│   - 输入 Shape: (200, 512)                                     │
│   - 计算 bucket_id: "1_2" (200 in bucket 1, 512 in bucket 2) │
│   - 检测到 bucket 变化                                          │
└─────────────────────────────┬───────────────────────────────────┘
                              │
                              v
┌─────────────────────────────────────────────────────────────────┐
│ 步骤 8: ShapeEnv.size_hint 再次被调用                          │
│   - 获取原始 hint 值                                            │
│   - 计算 boundary: 512 (因为 200 <= 512)                        │
│   - 注入 Guard: s0 <= 512                                      │
│   - 返回调整后的 hint: 256 (512 // 2)                           │
└─────────────────────────────┬───────────────────────────────────┘
                              │
                              v
┌─────────────────────────────────────────────────────────────────┐
│ 步骤 9: 触发第二次编译                                          │
│   - Guard 约束不同，触发重新编译                                │
│   - 生成针对 bucket 1 优化的 kernel                             │
└─────────────────────────────────────────────────────────────────┘
```

#### 2.2.7 扩展场景（Extension Scenario）

| 场景编号 | 扩展场景描述 | 处理方式 |
|----------|--------------|----------|
| E1 | 未设置 shaping_buckets | 功能不启用，使用默认编译行为 |
| E2 | buckets 为空列表 | 功能不启用，使用默认编译行为 |
| E3 | 输入 Shape 超出所有 bucket 边界 | 使用最大 bucket 进行处理 |
| E4 | Guard 注入失败 | 静默忽略异常，继续使用原始 hint |
| E5 | 相同 Bucket 再次调用 | 复用已编译的 kernel，不触发重编译 |

#### 2.2.8 DFX 属性

| DFX 属性 | 属性值 | 说明 |
|----------|--------|------|
| 可观测性 | 中等 | 通过日志可查看 Guard 注入信息 |
| 可维护性 | 高 | 模块化设计，职责清晰 |
| 可测试性 | 高 | 提供完整的单元测试覆盖 |
| 性能影响 | 轻微 | 仅在编译阶段有少量开销 |
| 可靠性 | 高 | 完善的异常处理和降级机制 |

## 3. 功能影响列表

### 3.1 对现有功能的影响

| 影响类型 | 影响范围 | 影响描述 |
|----------|----------|----------|
| 行为变更 | torch.compile | 启用功能后，不同 Bucket 的输入会触发不同的编译 |
| 行为变更 | Inductor Tiling | size_hint 返回值被调整，影响 Tiling 策略 |
| 无影响 | 其他 Backend | 非 Inductor backend 不受影响 |
| 无影响 | 静态编译 | dynamic=False 时功能不生效 |

### 3.2 对性能的影响

| 场景 | 影响 | 说明 |
|------|------|------|
| 未启用功能 | 无影响 | 正常编译流程 |
| 首次启用 | 轻微延迟 | Patch 操作和初始化 |
| Bucket 切换 | 增加编译次数 | 每个 Bucket 独立编译 |
| 相同 Bucket 复用 | 无影响 | 复用已有 kernel |

### 3.3 对资源的影响

| 资源类型 | 影响 | 说明 |
|----------|------|------|
| 内存 | 轻微增加 | 存储多个 Bucket 的编译结果 |
| 磁盘 | 可能增加 | 不同 Bucket 产生不同的 kernel 文件 |
| CPU/GPU | 编译时增加 | 多次编译开销 |

### 3.4 对兼容性的影响

| 兼容性类型 | 影响程度 | 说明 |
|------------|----------|------|
| API 兼容性 | 完全兼容 | 向下兼容，不影响现有代码 |
| 数据兼容性 | 完全兼容 | 不改变计算结果 |
| 版本兼容性 | 部分影响 | 需要 PyTorch 支持 torch.compile |

---

## 4. 实现设计

### 4.1 功能简介

该功能通过 Monkey Patch `ShapeEnv.size_hint` 方法，在 PyTorch 动态 Shape 编译过程中实现以下能力：

1. **Bucket 管理**：维护一组有序的边界值（buckets），用于划分输入 Shape
2. **Bucket ID 计算**：根据输入 Tensor 的 Shape 计算对应的 Bucket ID
3. **Guard 注入**：在 Symbol 推理过程中注入 `<= boundary` 的 Guard 约束
4. **Hint 调整**：将实际的 size_hint 值映射到 Bucket 对应的优化值

### 4.2 工作流程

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

## 4.1 核心类设计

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

### 4.3 UML 类图

#### 4.3.1 类图

```mermaid
classDiagram
    class NPUSizeHintBuckets {
        -_buckets: List[int]
        -_current_bucket_id: Optional[str]
        -_is_patched: bool
        -_in_guard_injection: bool
        +set_buckets(buckets: List[int]) : None
        +get_buckets() : List[int]
        +get_hint(real_val: int) : int
        +get_boundary(val: int) : int | "dyn"
        +get_bucket_index(real_val: int) : int
        +compute_bucket_id(shapes: List[Shape]) : str | None
        +set_current_bucket_id(bucket_id: str) : None
        +get_current_bucket_id() : str | None
    }

    class ShapeEnv {
        <<external>>
        +size_hint(expr, *args, **kwargs)
        +evaluate_expr(expr)
    }

    NPUSizeHintBuckets ..> ShapeEnv : uses
```

#### 4.3.2 时序图

```mermaid
sequenceDiagram
    participant User as 用户
    participant Compile as torch.compile
    participant Dynamo as Dynamo
    participant Buckets as NPUSizeHintBuckets
    participant SizeHint as ShapeEnv.size_hint
    participant Inductor as Inductor

    Note over User,Inductor: 场景：不同 Bucket 触发不同编译

    User->>Compile: torch.compile(fn, options={shaping_buckets: [128, 512, 1024]})
    Compile->>Dynamo: new_apply_options(options)
    Dynamo->>Buckets: set_buckets([128, 512, 1024])
    Dynamo->>Buckets: patch_inductor_size_hints()
    Buckets-->>Dynamo: patch 完成

    Note over User,Inductor: 第一次调用：Shape (32, 128)

    Compile->>Dynamo: new_call(fn, inputs)
    Dynamo->>Buckets: compute_bucket_id([32, 128])
    Buckets-->>Dynamo: bucket_id = "0_1"
    Dynamo->>Buckets: set_current_bucket_id("0_1")
    Dynamo->>Inductor: 触发编译

    Inductor->>SizeHint: size_hint(s0)
    SizeHint->>Buckets: get_boundary(32)
    Buckets-->>SizeHint: boundary = 128
    SizeHint->>SizeHint: evaluate_expr(s0 <= 128)
    SizeHint->>Buckets: get_hint(32)
    Buckets-->>SizeHint: hint = 64
    SizeHint-->>Inductor: 返回 sympy.Integer(64)
    Inductor-->>Compile: 编译完成，生成 kernel A

    Note over User,Inductor: 第二次调用：Shape (200, 512)，不同 Bucket

    Compile->>Dynamo: new_call(fn, inputs)
    Dynamo->>Buckets: compute_bucket_id([200, 512])
    Buckets-->>Dynamo: bucket_id = "1_2" (变化！)
    Dynamo->>Buckets: set_current_bucket_id("1_2")
    Dynamo->>Inductor: 触发重新编译

    Inductor->>SizeHint: size_hint(s0)
    SizeHint->>Buckets: get_boundary(200)
    Buckets-->>SizeHint: boundary = 512
    SizeHint->>SizeHint: evaluate_expr(s0 <= 512)
    SizeHint->>Buckets: get_hint(200)
    Buckets-->>SizeHint: hint = 256
    SizeHint-->>Inductor: 返回 sympy.Integer(256)
    Inductor-->>Compile: 重新编译，生成 kernel B

    Note over User,Inductor: 第三次调用：Shape (32, 128)，复用 bucket 0

    Compile->>Dynamo: new_call(fn, inputs)
    Dynamo->>Buckets: compute_bucket_id([32, 128])
    Buckets-->>Dynamo: bucket_id = "0_1" (相同)
    Dynamo->>Inductor: 复用已编译的 kernel A
    Inductor-->>Compile: 返回 kernel A 的结果
```

#### 4.3.3 状态图

```mermaid
stateDiagram-v2
    [*] --> Idle : 功能未启用
    Idle --> Patched : 设置 shaping_buckets
    Patched --> Bucket0 : 输入 Shape 落在 bucket 0
    Bucket0 --> Bucket1 : 输入 Shape 落在 bucket 1
    Bucket1 --> Bucket0 : 输入 Shape 落在 bucket 0
    Bucket0 --> Bucket2 : 输入 Shape 落在 bucket 2
    Bucket2 --> Bucket1 : 输入 Shape 落在 bucket 1
    Bucket1 --> Bucket2 : 输入 Shape 落在 bucket 2
    Bucket0 --> Bucket0 : 输入仍在 bucket 0
    Bucket1 --> Bucket1 : 输入仍在 bucket 1
    Bucket2 --> Bucket2 : 输入仍在 bucket 2
```

### 4.4 关键代码路径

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

### 4.5 Bucket 映射规则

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

### 4.6 实现接口设计

#### 4.6.1 配置项接口

```python
# torch_npu/utils/_dynamo.py 中的配置定义
class _CompileOptions:
    def __init__(self):
        self._config = {}
        ori_dict = self._config
        if "shaping_buckets" not in ori_dict:
            ori_dict["shaping_buckets"] = None
            self._config["shaping_buckets"] = _ConfigEntry(
                "shaping_buckets",
                None,
                lambda x: x if x is None or isinstance(x, list) else [x]
            )
```

#### 4.6.2 选项处理接口

```python
# torch_npu/utils/_dynamo.py 中的 new_apply_options
def new_apply_options(self, options: Optional[Dict[str, Any]]):
    # 处理 enable_shape_handling 选项（原有功能）
    if options is not None and options.get("enable_shape_handling", False):
        # ... 原有逻辑

    # 处理 shaping_buckets 选项（多组符号化功能）
    if options is not None and "shaping_buckets" in options:
        buckets = options.get("shaping_buckets")
        if buckets is not None:
            # 初始化 NPU Inductor
            if not is_inductor_npu_initialized():
                register_inductor_npu()
            # 设置 buckets 并 patch
            from torch_npu._inductor.size_hint_buckets import (
                NPUSizeHintBuckets,
                patch_inductor_size_hints
            )
            NPUSizeHintBuckets.set_buckets(buckets)
            patch_inductor_size_hints()

    # 调用原始 apply_options
    src_apply_options(self, options)
```

#### 4.6.3 调用入口接口

```python
# torch_npu/utils/_dynamo.py 中的 new_call
def new_call(self, model_, inputs_):
    # 注册 NPU Inductor
    register_inductor_npu()

    # 获取 buckets 配置
    from torch_npu._inductor.size_hint_buckets import NPUSizeHintBuckets
    buckets = NPUSizeHintBuckets.get_buckets()

    if buckets:
        # 提取输入 shapes
        shapes = []
        for inp in inputs_:
            if hasattr(inp, 'shape'):
                shapes.append(inp.shape)

        # 计算 bucket_id
        bucket_id = NPUSizeHintBuckets.compute_bucket_id(shapes)
        current_bucket_id = NPUSizeHintBuckets.get_current_bucket_id()

        # 如果 bucket 发生变化，更新当前 bucket_id
        if bucket_id is not None and bucket_id != current_bucket_id:
            logger.debug(f"Switching bucket: {current_bucket_id} -> {bucket_id}")
            NPUSizeHintBuckets.set_current_bucket_id(bucket_id)

    # 调用原始 call
    return src_call(self, model_, inputs_)
```

#### 4.6.4 环境变量接口

```python
# torch_npu/_inductor/size_hint_buckets.py
def _init_buckets_from_env():
    """从环境变量初始化档位"""
    env_val = os.environ.get("TORCHINDUCTOR_SHAPING_BUCKETS", "")
    if env_val:
        try:
            # 支持格式： "128,512,1024" 或 "128, 512, 1024"
            buckets = [int(x.strip()) for x in env_val.split(",") if x.strip()]
            NPUSizeHintBuckets.set_buckets(buckets)
        except ValueError:
            pass

# 模块加载时自动初始化
_init_buckets_from_env()
```

#### 4.6.5 接口调用流程

```mermaid
sequenceDiagram
    participant User as 用户代码
    participant Compile as torch.compile
    participant Options as _CompileOptions
    participant Dynamo as DynamoWrapper
    participant Buckets as NPUSizeHintBuckets
    participant Env as 环境变量

    User->>Compile: torch.compile(fn, options={shaping_buckets: [128, 512, 1024]})

    Compile->>Options: __init__()
    Options->>Options: 初始化 _config["shaping_buckets"]

    Compile->>Dynamo: compile()
    Dynamo->>Dynamo: new_apply_options(options)

    alt 通过 options 参数传入
        Dynamo->>Buckets: set_buckets([128, 512, 1024])
        Dynamo->>Buckets: patch_inductor_size_hints()
    else 通过环境变量传入
        Env->>Buckets: TORCHINDUCTOR_SHAPING_BUCKETS=128,512,1024
        Buckets->>Buckets: _init_buckets_from_env()
        Buckets->>Buckets: set_buckets([128, 512, 1024])
    end

    Note over Buckets: patch 已完成，后续调用自动生效
```

#### 4.6.6 接口约束

| 接口名称 | 约束类型 | 约束说明 |
|----------|----------|----------|
| `shaping_buckets` | 类型约束 | 必须是 `List[int]` 或 `None` |
| `shaping_buckets` | 值约束 | 列表元素必须是正整数 |
| `shaping_buckets` | 顺序约束 | 列表应按升序排列 |
| 环境变量 | 格式约束 | 逗号分隔的整数列表，如 "128,512,1024" |

---

## 5. 用户接口设计

### 5.1 接口方式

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

### 5.2 接口参数

| 参数名 | 类型 | 必填 | 默认值 | 说明 |
|--------|------|------|--------|------|
| `shaping_buckets` | `List[int]` | 否 | `[]` | 有序的 bucket 边界列表 |

### 5.3 返回值

- 返回编译后的函数，与普通 `torch.compile` 返回值一致

---

## 6. DFX 分析

### 6.1 Debuggability（可调试性）

| 特性 | 说明 | 实现方式 |
|------|------|----------|
| 日志输出 | Guard 注入日志 | `logger.debug(f"Injecting Guard: {sym} <= {boundary}")` |
| 状态查询 | 暴露 `_is_patched`, `_in_guard_injection` 等状态 | 类属性直接访问 |
| 环境变量 | 支持从环境变量初始化 | `TORCHINDUCTOR_SHAPING_BUCKETS` |

### 6.2 Performance（性能影响）

| 场景 | 影响 | 说明 |
|------|------|------|
| 未启用功能 | 无影响 | 只有设置 `shaping_buckets` 才触发 patch |
| 启用功能 | 轻微开销 | Guard 注入和 hint 计算开销极小 |
| 编译次数 | 增加 | 不同 bucket 触发多次编译，换取更优 Tiling |

### 6.3 Compatibility（兼容性）

| 特性 | 说明 |
|------|------|
| PyTorch 版本 | 需要支持 `ShapeEnv` 和 `torch.compile` |
| Backend | 仅针对 Inductor backend |
| dynamic 参数 | 仅在 `dynamic=True` 时有意义 |

### 6.4 Security（安全性）

| 特性 | 说明 |
|------|------|
| 代码注入 | 无外部代码注入，仅修改内存中对象 |
| 数据安全 | 仅处理 Shape 元数据，不涉及用户数据 |

### 6.5 Limitations（限制）

1. **整数 Shape 限制**：仅对整数类型的 Shape 维度生效
2. **符号变量命名**：依赖符号变量以 `s` 开头（`sym.name.startswith('s')`）
3. **单次 patch**：`_is_patched` 标记确保只 patch 一次，多次调用无效
4. **递归防护**：`_in_guard_injection` 防止 Guard 注入过程中的无限递归

---

## 7. 相关文件

| 文件路径 | 说明 |
|----------|------|
| `torch_npu/_inductor/size_hint_buckets.py` | 核心实现：NPUSizeHintBuckets 类和 patch 函数 |
| `torch_npu/utils/_dynamo.py` | 调用入口：集成到 torch.compile 流程 |
| `test/_inductor/test_size_hint_buckets.py` | 单元测试 |

---

## 8. 版本信息

- **Commit ID**: 9c93f3c8551a4ad5a10db19f5f027427df93317b
- **Author**: rain-666
- **Date**: 2026-03-05
- **Description**: 多组符号化功能
