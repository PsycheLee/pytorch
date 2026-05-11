# NPUGraphs

## 简介

`npugraphs` 是 `torch.compile()` 的图捕获后端，基于 NPUGraph（ACLGraph）技术实现。其核心思想与 PyTorch 原生的 CUDA Graphs 后端一致——将 NPU 内核序列捕获为静态图并缓存，通过一次捕获、多次复跑彻底消除 kernel 启动开销。

## 使能方式

```python
compiled_model = torch.compile(model, backend="npugraphs")
```

## 适用场景

- 输入形状固定、kernel 调用频繁的模型
- 需要彻底消除启动开销的高迭代训练/推理任务

## 约束

1. **必须固定输入形状**：捕获后无法修改 batch_size、序列长度等
2. **仅支持 NN 算子**：所有算子必须为 aclnn 算子方可入图
3. 如需动态形状支持，请考虑使用 Inductor 后端的 `reduce-overhead` 模式（NPUGraph Tree）

## 使用样例

```python
import torch
import torch.nn as nn

class SimpleMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(128, 256)
        self.fc2 = nn.Linear(256, 10)

    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))

model = SimpleMLP().npu()
compiled_model = torch.compile(
    model,
    backend="npugraphs"
)

fixed_input = torch.randn(32, 128).npu()
fixed_target = torch.randint(0, 10, (32,)).npu()

for _ in range(1000):
    output = compiled_model(fixed_input)
```

## 与 NPUGraph API 的关系

`torch.compile(backend="npugraphs")` 是对 NPUGraph 底层 API 的高级封装。如需更精细的捕获控制（如手动管理 Stream、分区域捕获等），请参考 **[NPUGraph](./pytorch_npugraph_desc.md)** 文档中的 `NPUGraph` 类、`graph()` 上下文管理器和 `make_graphed_callables` API。
