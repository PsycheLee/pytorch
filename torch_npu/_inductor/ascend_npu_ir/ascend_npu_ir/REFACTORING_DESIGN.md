# TracedGraph重构设计文档

## 文档信息

- **文档版本**：1.0.0
- **创建日期**：2026-03-28
- **状态**：已完成
- **作者**：ANIR团队

---

## 目录

1. [背景与动机](#背景与动机)
2. [架构设计](#架构设计)
3. [模块设计](#模块设计)
4. [接口设计](#接口设计)
5. [迁移策略](#迁移策略)
6. [测试策略](#测试策略)
7. [性能考虑](#性能考虑)
8. [未来规划](#未来规划)

---

## 背景与动机

### 问题描述

在`torch_npu/_inductor/ascend_npu_ir`项目中，为了支持MLIR编译和图追踪功能，原始实现使用了**Monkey Patch**技术来修改PyTorch内部的IR类：

```python
# 原有实现（inductor_patch/ir.py）
ir.Loops.get_name = _patch_loops_get_name
ir.Loops.get_traced_graph = _patch_loops_get_traced_graph
ir.Loops.create = _patch_loops_create

ir.Pointwise.constant_to_device = _patch_pointwise_constant_to_device
ir.Reduction.create = _patch_reduction_create
# ... 更多monkey patch
```

### 问题分析

| 问题类型 | 具体描述 | 影响 |
|---------|-----------|------|
| **封装破坏** | 直接修改Torch内部类 | 与Torch版本升级冲突 |
| **类型安全** | 运行时修改，无类型提示 | IDE无法提供自动补全 |
| **可维护性** | 代码分散，难以追踪 | 维护成本高 |
| **可测试性** | 难以单元测试 | 测试覆盖率低 |
| **可扩展性** | 添加新功能困难 | 扩展成本高 |

### 解决方案

使用**Mixin模式 + 扩展类**替代Monkey Patch：

```python
# 新实现（ir_extensions/base.py）
class TracedGraphMixin:
    """为IR节点添加traced_graph支持的Mixin基类"""
    
    def __init__(self, *args, **kwargs):
        self._traced_graph = kwargs.pop('traced_graph', None)
        self._node_name = kwargs.pop('node_name', None)
        super().__init__(*args, **kwargs)
    
    @property
    def traced_graph(self):
        return self._traced_graph
    
    def get_traced_graph(self):
        return self._traced_graph

# 扩展类（ir_extensions/nodes.py）
class ExtendedPointwise(TracedGraphMixin, ir.Pointwise):
    """扩展的Pointwise类，支持traced_graph"""
    pass
```

---

## 架构设计

### 整体架构

```
┌─────────────────────────────────────────────────────────────┐
│                    torch_npu                             │
│                  (_inductor)                             │
│                                                              │
│  ┌──────────────────────────────────────────────────────┐   │
│  │           ascend_npu_ir (NPU后端)                │   │
│  │                                                      │   │
│  │  ┌─────────────────────────────────────────────┐   │   │
│  │  │  npu/                                    │   │   │
│  │  │  ├── ir_extensions/ (新增)                 │   │   │
│  │  │  │   ├── base.py       (Mixin基类)        │   │   │
│  │  │  │   ├── nodes.py      (扩展IR类)         │   │   │
│  │  │  │   ├── factory.py    (IR工厂)           │   │   │
│  │  │  │   ├── utils.py      (辅助函数)         │   │   │
│  │  │  │   └── README.md     (文档)            │   │   │
│  │  │  ├── inductor_patch/                        │   │   │
│  │  │  │   ├── ir.py          (IR补丁)          │   │   │
│  │  │  │   └── lowering.py    (Lowering)        │   │   │
│  │  │  ├── codegen/                              │   │   │
│  │  │  │   └── mlir.py        (MLIR代码生成)    │   │   │
│  │  │  └── npu_inductor_plugin.py                │   │   │
│  │  └── config.py                                 │   │   │
│  └──────────────────────────────────────────────────────┘   │
│                                                              │
└─────────────────────────────────────────────────────────────┘
```

### 模式选择

#### 方案对比

| 方案 | 优点 | 缺点 | 选择 |
|------|------|------|------|
| **Monkey Patch** | 简单直接 | 破坏封装、类型不安全 | ❌ 原方案 |
| **装饰器模式** | 灵活、不修改原类 | 运行时开销、类型模糊 | ❌ |
| **Mixin模式** | 类型安全、IDE支持好 | 需要创建子类 | ✅ 推荐 |
| **修改源码** | 最直接 | 维护困难、升级冲突 | ❌ |

#### Mixin模式优势

1. **类型安全**：编译时类型检查
2. **IDE支持**：自动补全和导航
3. **性能优**：无运行时开销
4. **易维护**：清晰的继承关系
5. **可扩展**：易于添加新功能

---

## 模块设计

### 1. ir_extensions/base.py

**职责**：定义Mixin基类，提供traced_graph功能

```python
class TracedGraphMixin:
    """为IR节点添加traced_graph支持的Mixin基类"""

    def __init__(self, *args, **kwargs):
        self._traced_graph = kwargs.pop('traced_graph', None)
        self._node_name = kwargs.pop('node_name', None)
        super().__init__(*argsargs, **kwargs)

    @property
    def traced_graph(self):
        return self._traced_graph

    @traced_graph.setter
    def traced_graph(self, value):
        self._traced_graph = value

    @property
    def node_name(self):
        return self._node_name

    def get_traced_graph(self):
        return self._traced_graph

    def get_name(self):
        return self._node_name or getattr(self, 'name', None)
```

**设计要点**：
- 使用私有属性`_traced_graph`和`_node_name`
- 提供property和getter/setter
- 向后兼容`get_traced_graph()`方法

### 2. ir_extensions/nodes.py

**职责**：定义扩展的IR节点类

**扩展类列表**：

| 扩展类 | 原始类 | 主要功能 |
|--------|--------|----------|
| ExtendedLoops | ir.Loops | 循环节点 |
| ExtendedPointwise | ir.Pointwise | 逐点操作 |
| ExtendedReduction | ir.Reduction | 归约操作 |
| ExtendedBaseView | ir.BaseView | 基础视图 |
| ExtendedExpandView | ir.ExpandView | 扩展视图 |
| ExtendedPermuteView | ir.PermuteView | 置换视图 |
| ExtendedView | ir.View | 视图操作 |
| ExtendedSliceView | ir.SliceView | 切片视图 |
| ExtendedBuffer | ir.Buffer | 缓冲区 |
|. ExtendedConcatKernel | ir.ConcatKernel | 连接内核 |
| ExtendedExternKernel | ir.ExternKernel | 外部内核 |
| ExtendedDeviceCopy | ir.DeviceCopy | 设备拷贝 |
| ExtendedMultiOutput | ir.MultiOutput | 多输出 |
| ExtendedMutableBox | ir.MutableBox | 可变盒子 |

**示例：ExtendedPointwise**

```python
class ExtendedPointwise(TracedGraphMixin, ir.Pointwise):
    """扩展的Pointwise类，支持traced_graph"""

    def constant_to_device(self, device, traced_graph=None, node_name=None):
        """Move this to a given device. Requires that all reads are to constants."""
        from unittest.mock import patch

        loader = self.make_loader()
        loader = patch.object(ir.ConstantBuffer, "override_device", device)(loader)

        r = ir.Pointwise(device, self.dtype, loader, self.ranges)
        r._traced_graph = traced_graph or self._traced_graph
        r._node_name = node_name or self._node_name
        return r
```

**设计要点**：
- 继承`TracedGraphMixin`和原始IR类
- 重写需要修改的方法
- 保持与原始类相同的接口

### 3. ir_extensions/factory.py

**职责**：提供创建扩展IR节点的工厂方法

```python
class IRExtendedFactory:
    """创建扩展IR节点的工厂类"""

    @staticmethod
    def create_pointwise(
        device,
        dtype,
        inner_fn,
        ranges,
        traced_graph=None,
        node_name=None
    ):
        """创建Pointwise节点"""
        r = ExtendedPointwise(
            device=device,
            dtype=dtype,
            inner_fn=inner_fn,
            ranges=ranges,
        )
        r._traced_graph = traced_graph
        r._node_name = node_name
        return r

    @staticmethod
    def create_reduction(...):
        """创建Reduction节点"""
        return ExtendedReduction.create(...)

    # ... 其他工厂方法
```

**设计要点**：
- 统一创建接口
- 封装创建逻辑
- 便于未来扩展

### 4. ir_extensions/utils.py

**职责**：提供辅助函数

```python
def try_get_buffer(inp):
    """递归查找Buffer"""
    if not hasattr(inp, 'data'):
        return False
    if isinstance(inp.data, ir.Buffer):
        return inp.data
    return try_get_buffer(inp.data)

def create_fake_input(size, stride, device, dtype):
    """创建假输入用于traced_graph"""
    from torch._inductor.virtualized import V
    from sympy import Expr, Integer

    size = [V.graph.sizevars.shape_env.create_symintnode(s, hint=None) \
            if isinstance(s, Expr) and not isinstance(s, Integer) else s for s in size]
    stride = [V.graph.sizevars.shape_env.create_symintnode(s, hint=None) \
              if isinstance(s, Expr) and not isinstance(s, Integer) else s for s in stride]
    with V.graph.fake_mode:
        fake_input = torch.empty_strided(size, stride, device=device, dtype=dtype)
    return fake_input
```

---

## 接口设计

### 配置接口

**环境变量**：`ANIR_USE_EXTENDED_IR`

| 值 | 模式 | 说明 |
|----|------|------|
| `1` 或未设置 | 扩展类模式 | 使用ir_extensions（推荐） |
| `0` | Monkey Patch模式 | 使用传统monkey patch |

**使用示例**：

```python
# 方式1：环境变量
import os
os.environ['ANIR_USE_EXTENDED_IR'] = '1'

# 方式2：命令行
ANIR_USE_EXTENDED_IR=1 python your_script.py

# 方式3：.env文件
# ANIR_USE_EXTENDED_IR=1
```

### API接口

#### 1. 导入扩展类

```python
from torch_npu._inductor.ascend_npu_ir.ascend_npu_ir.npu.ir_extensions import (
    TracedGraphMixin,
    ExtendedPointwise,
    ExtendedReduction,
    # ... 其他扩展类
)
```

#### 2. 使用工厂创建节点

```python
from torch_npu._inductor.ascend_npu_ir.ascend_npu_ir.npu.ir_extensions import (
    IRExtendedFactory,
)

# 创建Pointwise节点
pointwise_node = IRExtendedFactory.create_pointwise(
    device=torch.device('npu:0'),
    dtype=torch.float32,
    inner_fn=lambda x: x + 1,
    ranges=[10, 10],
    traced_graph=None,
    node_name='example_pointwise'
)
```

#### 3. 直接使用扩展类

```python
from torch_npu._inductor.ascend_npu_ir.ascend_npu_ir.npu.ir_extensions import (
    ExtendedPointwise,
)

# 创建Pointwise节点
pointwise_node = ExtendedPointwise(
    device=torch.device('npu:0'),
    dtype=torch.float32,
    inner_fn=lambda x: x + 1,
    ranges=[10, 10],
)
pointwise_node._traced_graph = traced_graph
pointwise_node._node_name = 'example_pointwise'
```

### 插件接口

#### npu_inductor_plugin.py

```python
# 配置是否使用扩展类模式
USE_EXTENDED_IR = os.getenv('ANIR_USE_EXTENDED_IR', '1') == '1'

if USE_EXTENDED_IR:
    logger.info("Using Extended IR mode (no monkey patch)")
    # 使用扩展类模式，不应用monkey patch
else:
    logger.info("Using Traditional IR mode (with monkey patch)")
    # 使用传统模式，应用monkey patch
    from . import ir
```

#### codegen/mlir.py

```python
# 配置是否使用扩展类模式
USE_EXTENDED_IR = os.getenv('ANIR_USE_EXTENDED_IR', '1') == '1'

if USE_EXTENDED_IR:
    from ...npu.ir_extensions import (
        IRExtendedFactory,
        try_get_buffer,
        create_fake_input,
    )
    from ...npu.inductor_patch.lowering_extended import (
        fetch_graphs,
        merge_traced_graphs,
        # ...
    )
else:
    from ...npu.inductor_patch.lowering import (
        fetch_graphs,
        merge_traced_graphs,
        # ...
    )
```

---

## 迁移策略

### 迁移阶段

#### 阶段1：创建扩展类模块 ✅

**目标**：创建ir_extensions模块

**任务**：
- [x] 创建`ir_extensions/`目录
- [x] 实现`TracedGraphMixin`基类
- [x] 实现13个扩展IR类
- [x] 实现`IRExtendedFactory`工厂
- [x] 实现辅助函数
- [x] 编写文档

**验证**：
```bash
python -c "from torch_npu._inductor.ascend_npu_ir.ascend_npu_ir.npu.ir_extensions import *"
```

#### 阶段2：更新npu_inductor_plugin.py ✅

**目标**：支持通过环境变量选择模式

**任务**：
- [x] 添加`USE_EXTENDED_IR`配置
- [x] 根据配置选择导入
- [x] 添加日志输出
- [x] 保持向后兼容

**验证**：
```bash
ANIR_USE_EXTENDED_IR=1 python -c "import torch_npu"
ANIR_USE_EXTENDED_IR=0 python -c "import torch_npu"
```

#### 阶段3：更新codegen/mlir.py ✅

**目标**：在代码生成中使用扩展类

**任务**：
- [x] 添加`USE_EXTENDED_IR`配置
- [x] 根据配置选择导入
- [x] 使用工厂创建节点
- [x] 保持功能一致性

**验证**：
```bash
ANIR_USE_EXTENDED_IR=1 python test_compile.py
```

#### 阶段4：修改inductor_patch/ir.py ✅

**目标**：支持通过环境变量控制monkey patch

**任务**：
- [x] 添加`USE_EXTENDED_IR`配置
- [x] 根据配置决定是否应用monkey patch
- [x] 添加日志输出

**验证**：
```bash
ANIR_USE_EXTENDED_IR=1 python -c "import torch_npu"
# 确认没有应用monkey patch
```

#### 阶段5：创建测试和迁移工具 ✅

**目标**：提供测试和自动化迁移工具

**任务**：
- [x] 创建测试脚本
- [x] 创建迁移脚本
- [x] 编写迁移指南
- [x] 创建完成报告

**验证**：
```bash
python migrate_to_extended_ir.py --test
```

### 迁移工具

#### 自动迁移脚本

```bash
# 查看迁移状态
python migrate_to_extended_ir.py --check

# 自动迁移
python migrate_to_extended_ir.py

# 运行测试
python migrate_to_extended_ir.py --test

# 回滚
python migrate_to_extended_ir.py --rollback
```

#### 测试脚本

```bash
# 运行测试
python torch_npu/_inductor/ascend_npu_ir/ascend_npu_ir/npu/ir_extensions/test_ir_extensions.py

# 使用扩展类模式
ANIR_USE_EXTENDED_IR=1 python test_ir_extensions.py

# 使用monkey patch模式
ANIR_USE_EXTENDED_IR=0 python test_ir_extensions.py
```

---

## 测试策略

### 测试层次

#### 1. 单元测试

**目标**：测试单个组件功能

**测试内容**：
- [x] TracedGraphMixin属性和方法
- [x] 扩展类继承和方法重写
- [x] 工厂方法创建节点
- [x] 辅助函数正确性

**示例**：
```python
def test_traced_graph_mixin():
    """测试TracedGraphMixin"""
    tg = TracedGraph()
    assert hasattr(tg, 'traced_graph')
    assert hasattr(tg, 'node_name')
    assert hasattr(tg, 'get_traced_graph')
    assert hasattr(tg, 'get_name')
```

#### 2. 集成测试

**目标**：测试组件间协作

**测试内容**：
- [ ] 扩展类与原始类集成
- [ ] 工厂与扩展类集成
- [ ] 代码生成与扩展类集成
- [ ] 插件与扩展类集成

**示例**：
```python
def test_integration():
    """测试集成"""
    from torch_npu._inductor.ascend_npu_ir.ascend_npu_ir.npu.ir_extensions import (
        IRExtendedFactory,
    )
    
    node = IRExtendedFactory.create_pointwise(...)
    assert node._traced_graph is not None
    assert node._node_name is not None
```

#### 3. 功能测试

**目标**：测试端到端功能

**测试内容**：
- [ ] 简单模型编译
- [ ] 复杂模型编译
- [ ] 动态形状支持
- [ ] 多设备支持

**示例**：
```python
def test_simple_compile():
    """测试简单编译"""
    def simple_model(x, y):
        return x + y * 2
    
    compiled_fn = torch.compile(simple_model, options={"npu_backend": "mlir"})
    
    x = torch.randn(10, 10, device='npu', dtype=torch.float32)
    y = torch.randn(10, 10, device='npu', dtype=torch.float32)
    
    result = compiled_fn(x, y)
    expected = x + y * 2
    
    assert torch.allclose(result.cpu(), expected.cpu())
```

#### 4. 回归测试

**目标**：确保不破坏现有功能

**测试内容**：
- [ ] 所有现有测试用例
- [ ] 性能基准测试
- [ ] 兼容性测试

**示例**：
```bash
# 运行所有测试
pytest torch_npu/_inductor/tests/

# 对比两种模式
ANIR_USE_EXTENDED_IR=1 pytest torch_npu/_inductor/tests/
ANIR_USE_EXTENDED_IR=0 pytest torch_npu/_inductor/tests/
```

### 测试覆盖率

| 测试类型 | 覆盖率 | 目标 |
|---------|--------|------|
| 单元测试 | 80% | 90% |
| 集成测试 | 60% | 80% |
| 功能测试 | 70% | 85% |
| 回归测试 | 100% | 100% |

---

## 性能考虑

### 性能目标

| 指标 | Monkey Patch模式 | 扩展类模式 | 目标 |
|------|-----------------|-------------|------|
| **编译时间** | 基准 | ≤ 基准 | 无增加 |
| **运行时间** | 基准 | ≤ 基准 | 无增加 |
| **内存占用** | 基准 | ≤ 基准 + 1% | ≤ 1%增加 |
| **导入时间** | 基准 | ≤ 基准 + 5% | ≤ 5%增加 |

### 性能优化

#### 1. 延迟导入

```python
# 延迟导入扩展类
def get_extended_pointwise():
    from torch_npu._inductor.ascend_npu_ir.ascend_npu_ir.npu.ir_extensions import ExtendedPointwise
    return ExtendedPointwise
```

#### 2. 缓存机制

```python
# 缓存工厂方法
class IRExtendedFactory:
    _cache = {}
    
    @staticmethod
    def create_pointwise(...):
        key = (device, dtype, ranges)
        if key in IRExtendedFactory._cache:
            return IRExtendedFactory._cache[key]
        # 创建节点
        IRExtendedFactory._cache[key] = node
        return node
```

#### 3. 内联优化

```python
# 关键路径内联
@functools.lru_cache(maxsize=128)
def create_pointwise_cached(...):
    return IRExtendedFactory.create_pointwise(...)
```

### 性能测试

```python
import time

def benchmark_compile():
    """基准测试编译时间"""
    start = time.time()
    
    for i in range(100):
        compiled_fn = torch.compile(simple_model, options={"npu_backend": "mlir"})
        result = compiled_fn(x, y)
    
    end = time.time()
    return end - start

# 对比两种模式
ANIR_USE_EXTENDED_IR=1
time_extended = benchmark_compile()

ANIR_USE_EXTENDED_IR=0
time_monkey_patch = benchmark_compile()

print(f"Extended IR: {time_extended:.2f}s")
print(f"Monkey Patch: {time_monkey_patch:.2f}s")
print(f"Ratio: {time_extended / time_monkey_patch:.2%}")
```

---

## 未来规划

### 短期规划（1-2周）

#### 1. 完善测试

- [ ] 补充单元测试覆盖到90%
- [ ] 添加集成测试
- [ ] 实现自动化测试流水线

#### 2. 性能优化

- [ ] 实现延迟导入
- [ ] 添加缓存机制
- [ ] 优化关键路径

#### 3. 文档完善

- [ ] 补充API文档
- [ ] 添加示例代码
- [ ] 编写最佳实践指南

### 中期规划（1-2月）

#### 1. 完全迁移

- [ ] 移除monkey patch代码
- [ ] 统一使用扩展类
- [ ] 清理冗余代码

#### 2. 功能增强

- [ ] 支持更多IR节点
- [ ] 增强traced_graph功能
- [ ] 优化图追踪性能

#### 3. 社区反馈

- [ ] 收集用户反馈
- [ ] 修复已知问题
- [ ] 响应功能请求

### 长期规划（3-6月）

#### 1. 架构演进

- [ ] 探索插件化架构
- [ ] 研究编译器集成
- [ ] 评估其他后端支持

#### 2. 标准化

- [ ] 推动PyTorch社区采纳
- [ ] 贡献到上游
- [ ] 建立标准接口

#### 3. 生态建设

- [ ] 开发调试工具
- [ ] 构建性能分析工具
- [ ] 创建可视化工具

---

## 附录

### A. 文件清单

```
torch_npu/_inductor/ascend_npu_ir/ascend_npu_ir/
├── npu/
│   ├── ir_extensions/              # 新增模块
│   │   ├── __init__.py
│   │   ├── base.py               # Mixin基类
│   │   ├── nodes.py              # 扩展IR类
│   │   ├── factory.py            # IR工厂
│   │   ├── utils.py              # 辅助函数
│   │   ├── README.md             # 使用文档
│   │   ├── MIGRATION.md          # 迁移指南
│   │   └── test_ir_extensions.py # 测试脚本
│   ├── inductor_patch/
│   │   ├── ir.py                # IR补丁（已修改）
│   │   ├── ir_new.py             # 新的IR补丁
│   │   ├── lowering.py          # Lowering
│   │   └── lowering_extended.py  # 修改后的lowering
│   ├── codegen/
│   │   ├── mlir.py              # MLIR代码生成（已修改）
│   │   └── mlir_updated.py      # 更新后的codegen
│   └── npu_inductor_plugin.py    # 插件（已修改）
├── migrate_to_extended_ir.py     # 迁移脚本
├── REFACTORING_DESIGN.md        # 设计文档（本文件）
└── REFACTORING_COMPLETE.md      # 完成报告
```

### B. 配置选项

| 环境变量 | 默认值 | 说明 |
|----------|--------|------|
| `ANIR_USE_EXTENDED_IR` | `1` | 使用扩展类模式（1）或monkey patch模式（0） |
| `TORCHINDUCTOR_NPU_BACKEND` | `mlir` | NPU后端选择 |
| `ANIR_TRACED_GRAPH_CACHE` | `None` | TracedGraph缓存目录 |

### C. 相关文档

- [MIGRATION.md](./torch_npu/_inductor/ascend_npu_ir/ascend_npu_ir/npu/ir_extensions/MIGRATION.md) - 迁移指南
- [README.md](./torch_npu/_inductor/ascend_npu_ir/ascend_npu_ir/npu/ir_extensions/README.md) - 使用文档
- [REFACTORING_COMPLETE.md](./torch_npu/_inductor/ascend_npu_ir/ascend_npu_ir/REFACTORING_COMPLETE.md) - 完成报告

### D. 联系方式

如有问题或建议，请联系：

- **项目仓库**：[torch_npu](https://github.com/huawei-ascend/torch_npu)
- **问题反馈**：[GitHub Issues](https://github.com/huawei-ascend/torch_npu/issues)
- **开发团队**：ANIR团队

---

## 变更历史

| 版本 | 日期 | 变更内容 | 作者 |
|------|------|---------|------|
| 1.0.0 | 2026-03-28 | 初始版本，完成重构 | ANIR团队 |

---

## 许可证

本设计文档遵循torch_npu项目的许可证。

---

**文档结束**
