# PyTorch编译模式（torch.compile）

## 简介

torch.compile\(\)是PyTorch 2.0+推出的核心优化接口，通过“动态图捕获+静态图优化+高效代码生成”的方式显著加速模型训练和推理任务。Ascend Extension for PyTorch在2.6.0以上版本已支持该特性，为用户提供三种常用的backend配置选项，分别是torch.compile\(backend="inductor"\)、torch.compile\(backend="npugraphs"\)和torch.compile\(backend="npugraph_ex"\)。

torch.compile\(\)包含如下核心组件：

**表 1**  核心组件

| 组件                 |定位| 作用                                                                                                       |
|--------------------|--|----------------------------------------------------------------------------------------------------------|
| Dynamo             |前端编译器（代码转换器）| TorchDynamo能够JIT（即时）将用户的eager（动态图）代码编译为FX Graph（PyTorch的中间表示），进而交给其他lowering编译器（如Inductor-负责将图转换为高效机器码的后端编译器）进行编译，最终生成优化过后的底层机器代码，达到加速效果。 |
| Inductor           |后端编译器（高效代码生成器）| 具备基于多种模式（包括Triton/MLIR/DVM）的自动生成高性能算子能力，能够显著减少开发者手动设计Tiling、管理内存等工作量。支持算子融合等图优化策略，通过减少内存访问次数来提升性能。  |
| NPUGraph（ACLGraph） |硬件级下沉优化（NPU操作录制）| 捕获一系列NPU操作（如 kernel 调用、内存拷贝）组成静态图缓存在NPU device设备上；一次捕获、多次复跑，避免重复的 kernel 启动开销（kernel launch overhead）。   |
| NPUGraph_EX        |轻量化高性能图后端| 融合了ACLGraph的图下沉调度能力，在PyTorch FX图上叠加亲和NPU的图优化和编译缓存复用等能力，进一步加速大模型在NPU上编译运行。                                |
| NPUGraph Tree      |动态形状路由与子图管理| 管理多个有关联的 NPUGraphs，让 NPUGraph的优化收益能覆盖动态形状场景，而非仅局限于固定形状，优化段图场景多个子图的内存使用。                                  |

## 后端选择

torch.compile\(\)支持三种编译后端，可根据场景需求选择：

| 后端                                         | 使能方式 | 适用场景 |
|--------------------------------------------|----------|----------|
| **[Inductor](./pytorch_inductor_desc.md)** | `backend=”inductor”`（默认） | 迭代次数多、单步计算量中等，支持Triton/MLIR/DVM三种算子编译器 |
| **[NPUGraph](./pytorch_npugraph_desc.md)** | `backend=”npugraphs”` | 输入形状固定、kernel调用频繁，彻底消除启动开销 |
| **[NPUGraph_EX](./pytorch_npugraph_ex_desc.md)**                          | `backend=”npugraph_ex”` | 大模型推理加速，与服务化框架无缝对接 |

## 接口说明

> [!NOTICE]
>
> Inductor后端需安装最新版本的Triton-Ascend依赖包，具体可参考[Triton-Ascend说明文档](https://gitcode.com/Ascend/triton-ascend/blob/master/docs/sources/getting-started/installation.md)。<br>
> Inductor后端使用MLIR模式时需额外安装Torch-MLIR依赖包，可以在[Torch-MLIR归档地址](https://repo.oepkgs.net/ascend/pytorch/vllm/torch/)下载。

**接口原型：**

```python
def compile(model, *, fullgraph = False, dynamic = None, backend = “inductor”, mode = None, options = None, disable = False)
```

**参数说明：**

**表 2**  参数说明

| 参数 | 类型 | 默认值 | 说明 |
|------|------|--------|------|
| model | nn.Module | 必填 | 待编译的模型 |
| fullgraph | bool | False | 是否强制整图编译 |
| dynamic | bool | None | 是否启用动态shape编译 |
| backend | str | “inductor” | 编译后端，支持`inductor`、`npugraphs`、`npugraph_ex` |
| mode | str | None | 编译模式，支持`None`和`”reduce-overhead”` |
| options | dict | None | 编译选项，详见下方说明 |
| disable | bool | False | 是否关闭torch.compile能力 |

**编译选项（options）：**

| 选项 | 支持后端 | 说明 |
|------|----------|------|
| `triton.cudagraphs` | inductor, npugraphs | Triton相关配置 |
| `trace.enabled` | inductor, npugraphs | 跟踪开关 |
| `enable_shape_handling` | inductor, npugraphs | 形状处理配置 |
| `npu_backend` | inductor, npugraphs | 指定算子编译器（`”mlir”` 或 `”dvm”`） |
| npugraph_ex专属选项 | npugraph_ex | 参考 [npugraph_ex后端](https://gitcode.com/Ascend/torchair/blob/master/docs/zh/npugraph_ex/npugraph_ex.md) |

该接口详情可参考原生[torch.compile](https://docs.pytorch.org/docs/stable/generated/torch.compile.html)。

## 使用样例

- Inductor后端`torch.compile(backend="inductor")`示例：

    ```Python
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

- NPUGraph后端`torch.compile(backend="npugraphs")`示例：

    ```Python
    # 运行
    import torch
    import torch.nn as nn
    
    # 1. 定义模型（同模式1，需确保输入形状固定）
    class SimpleMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(128, 256)
            self.fc2 = nn.Linear(256, 10)
    
        def forward(self, x):
            x = torch.relu(self.fc1(x))
            return self.fc2(x)
    
    # 2. 编译模型（指定 npugraphs 后端）
    model = SimpleMLP().npu()
    compiled_model = torch.compile(
        model,
        backend="npugraphs"  # 核心：启用 NPUGraph 优化
    )
    
    # 3. 训练/推理（必须保证输入形状固定！）
    optimizer = torch.optim.Adam(compiled_model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    # 注意：npugraphs 要求每次输入形状、步长等完全一致
    fixed_input = torch.randn(32, 128).npu()  # 固定形状（32, 128）
    fixed_target = torch.randint(0, 10, (32,)).npu()
    
    for _ in range(1000):  # 高迭代次数场景（复跑收益更明显）
        output = compiled_model(fixed_input)
        loss = criterion(output, fixed_target)
    
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    ```
  
- NPUGraph_EX后端`torch.compile(backend="npugraph_ex")`示例：

    ```Python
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
    
    # 3. 训练/推理
    input_data = torch.randn(32, 128).npu() 
    
    for _ in range(1000):  # 高迭代次数场景（复跑收益更明显）
        output = compiled_model(input_data)
    ```

## 约束说明

1. 优化器（optimizer）通常不入图，优化器的step\(\)包含Python侧动态逻辑（如学习率调度、梯度累积、自适应更新规则），难以被静态图捕获。
2. torch.compile\(backend="npugraphs"\)必须固定输入形状（捕获后无法修改 batch\_size、序列长度等）。torch.compile\(backend="inductor"\)支持动态形状，但会触发重新编译（增加开销），建议尽量固定形状。
3. 使用NPUGraph（ACLGraph）时需要判断算子在replay时是否需要更新，如需更新，启用update机制。
4. 仅算子全部为NN算子时，方可使用NPUGraph（ACLGraph）。
