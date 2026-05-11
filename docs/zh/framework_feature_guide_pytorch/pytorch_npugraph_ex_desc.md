# NPUGraph_EX

## 简介

NPUGraph_EX是torch_npu提供的轻量化高性能图后端，通过`torch.compile(backend="npugraph_ex")`使能。它融合了ACLGraph的图下沉调度能力，在PyTorch FX图上叠加NPU亲和的图优化和编译缓存复用等能力，进一步加速大模型在NPU上的编译运行。

### 与NPUGraph（ACLGraph）的区别

| 特性 | NPUGraph | NPUGraph_EX |
|------|----------|-------------|
| 优化层级 | ACL层图下沉 | FX图优化 + ACL图下沉 |
| 图优化 | 无 | FX图级别优化（算子融合、常量折叠等） |
| 编译缓存 | 无 | 支持编译缓存复用 |
| 适用场景 | 通用图下沉场景 | 大模型推理、服务化框架对接 |
| 后端使能 | `backend="npugraphs"` | `backend="npugraph_ex"` |

### 核心优势

1. **FX图优化**：在图下沉之前进行FX图级别的优化，减少冗余计算
2. **编译缓存复用**：相同子图的编译结果可复用，减少重复编译开销
3. **服务化对接**：与主流服务化框架快速、无缝地对接
4. **大模型推理加速**：针对大模型推理场景进行了专门优化

## 使能方式

```python
import torch
import torch_npu

model = MyModel().npu()

# 使能NPUGraph_EX后端
compiled_model = torch.compile(model, backend="npugraph_ex")

# 使用编译后的模型
output = compiled_model(input_data)
```

## 使用样例

```python
import torch
import torch.nn as nn

# 1. 定义模型
class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(128, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        return self.fc2(x)

# 2. 编译模型（指定 npugraph_ex 后端）
model = SimpleMLP().npu()
compiled_model = torch.compile(
    model,
    backend="npugraph_ex"  # 核心：启用 NPUGraph_EX 优化
)

# 3. 推理
input_data = torch.randn(32, 128).npu()

for _ in range(1000):  # 高迭代次数场景（复跑收益更明显）
    output = compiled_model(input_data)
```

## 约束说明

1. **固定形状**：NPUGraph_EX要求输入形状固定，不支持动态形状
2. **算子支持**：仅支持NPU亲和的算子，部分算子可能fallback到eager执行
3. **依赖**：需要正确安装TorchAir相关依赖

## 相关文档

- [PyTorch图模式](./pytorch_graph_mode.md) — 图模式整体概览
- [PyTorch编译模式](./pytorch_compilation_mode.md) — torch.compile接口详解
- [NPUGraph](./pytorch_npugraph_desc.md) — 另一种图模式后端
- [TorchAir文档](https://gitcode.com/Ascend/torchair/docs) — NPUGraph_EX的详细使用指南
