# TracedGraph重构迁移指南

## 概述

本文档说明如何从使用monkey patch的`inductor_patch/ir.py`迁移到使用扩展类的`ir_extensions/`模块。

## 架构对比

### 原有架构（Monkey Patch）

```
inductor_patch/ir.py
    ├── 修改torch._inductor.ir类
    ├── 添加traced_graph属性
    └── 破坏封装
```

### 新架构（扩展类）

```
ir_extensions/
    ├── base.py          # TracedGraphMixin基类
    ├── nodes.py         # 扩展的IR节点类
    ├── factory.py       # IR节点工厂
    ├── utils.py         # 辅助函数
    └── README.md        # 使用文档
```

## 迁移步骤

### 步骤1：更新导入

**原代码：**
```python
# npu_inductor_plugin.py
from .inductor_patch import ir  # 应用monkey patch
```

**新代码：**
```python
# npu_inductor_plugin.py
# 不再需要导入ir.py应用monkey patch
# 使用扩展类替代
```

### 步骤2：修改lowering.py导入

**原代码：**
```python
# npu/inductor_patch/lowering.py
from torch._inductor import ir
# 使用原始IR类
```

**新代码：**
```python
# npu/inductor_patch/lowering_extended.py
from ..ir_extensions import (
    ExtendedPointwise as Pointwise,
    ExtendedReduction as Reduction,
    ExtendedBaseView as BaseView,
    ExtendedExpandView as ExpandView,
    ExtendedPermuteView as PermuteView,
    ExtendedView as View,
    ExtendedSliceView as SliceView,
    ExtendedBuffer as Buffer,
    ExtendedConcatKernel as ConcatKernel,
    ExtendedExternKernel as ExternKernel,
    ExtendedDeviceCopy as DeviceCopy,
    ExtendedMultiOutput as MultiOutput,
    ExtendedMutableBox as MutableBox,
    IRExtendedFactory,
    try_get_buffer,
    create_fake_input,
)
# 使用扩展类
```

### 步骤3：更新IR节点创建

**原代码：**
```python
# 使用monkey patch后的类
r = ir.Pointwise.create(
    device=device,
    dtype=dtype,
    inner_fn=inner_fn,
    ranges=ranges,
    traced_graph=traced_graph,
    node_name=node_name
)
```

**新代码：**
```python
# 使用扩展类或工厂
r = IRExtendedFactory.create_pointwise(
    device=device,
    dtype=dtype,
    inner_fn=inner_fn,
    ranges=ranges,
    traced_graph=traced_graph,
    node_name=node_name
)
```

### 步骤4：更新npu_inductor_plugin.py

**原代码：**
```python
# npu/npu_inductor_plugin.py
from ..npu import inductor_patch  # 应用所有monkey patch
```

**新代码：**
```python
# npu/npu_inductor_plugin.py
# 不再需要monkey patch
# 直接使用扩展类
```

## 优势

1. **类型安全**：扩展类提供类型提示
2. **IDE支持**：更好的自动补全和导航
3. **可维护性**：代码结构清晰
4. **向后兼容**：不破坏Torch内部类
5. **可测试性**：易于单元测试

## 注意事项

1. **渐进迁移**：可以逐步迁移，保持向后兼容
2. **配置开关**：通过配置控制使用哪种模式
3. **测试验证**：迁移后需要充分测试

## 回滚方案

如果迁移出现问题，可以通过环境变量回滚：

```python
import os
os.environ['USE_EXTENDED_IR'] = '0'
```

然后在`ir_new.py`中：

```python
USE_EXTENDED_IR = os.getenv('USE_EXTENDED_IR', '1') == '1'
```

## 示例

### 完整示例

```python
# example.py
import torch
import torch_npu

# 使用扩展类模式
from torch_npu._inductor.ascend_npu_ir.ascend_npu_ir.npu.ir_extensions import (
    ExtendedPointwise as Pointwise,
    IRExtendedFactory,
)

# 创建扩展IR节点
pointwise_node = IRExtendedFactory.create_pointwise(
    device=torch.device('npu:0'),
    dtype=torch.float32,
    inner_fn=lambda x: x + 1,
    ranges=[10, 10],
    traced_graph=None,
    node_name='example_pointwise'
)
```

## 支持

如有问题，请联系开发团队或查看：
- `ir_extensions/README.md`
- `inductor_patch/ir_new.py`
