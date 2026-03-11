# PyTorch编译模式（torch.compile）

## 简介

torch.compile\(\)是PyTorch 2.0+推出的核心优化接口，通过"动态图捕获+静态图优化+高效代码生成"的方式显著加速模型训练和推理任务。Ascend Extension for PyTorch在2.6.0以上版本已支持该特性，为用户提供两种常用的backend配置选项，分别是torch.compile\(backend="inductor"\)和torch.compile\(backend="npugraphs"\)。

torch.compile\(\)包含如下核心组件：

**表 1**  核心组件

|组件|定位|作用|
|--|--|--|
|Dynamo|前端编译器（代码转换器）|TorchDynamo能够JIT（即时）将用户的eager（动态图）代码编译为FX Graph，进而交给其他lowering编译器（如Inductor）进行编译，最终生成优化过后的底层机器代码，达到加速效果。|
|Inductor|后端编译器（高效代码生成器）|具备基于triton-ascend与自动生成高性能算子的能力，能够显著减少开发者手动设计Tiling、管理内存等工作量。支持算子融合等图优化策略，通过减少内存访问次数来提升性能。|
|MLIR|后端编译器（高效代码生成器）|作为 Inductor-MLIR 的核心层，将 FX Graph 转换为 MLIR 多层级中间表示（IR）；通过跨层级的优化策略（如算子拆分与融合、数据类型优化、计算图化简），兼顾编译灵活性与优化深度，适配不同硬件的编译特性|
|NPUGraph（aclgraph）|硬件级下沉优化（NPU操作录屏）|捕获一系列NPU操作（如 kernel 调用、内存拷贝）组成静态图缓存在NPU device设备上；一次捕获、多次复跑，避免重复的 kernel 启动开销（kernel launch overhead）。|
|NPUGraph Tree|动态形状路由与子图管理|管理多个有关联的 NPUGraphs，让 NPUGraph的优化收益能覆盖动态形状场景，而非仅局限于固定形状，优化段图场景多个子图的内存使用。|


## 使用场景

Inductor后端：通过torch.compile(backend="inductor")使能，以降低Python开销和kernel启动开销为核心，通过Dynamo+Inductor协同，在不改变模型逻辑的前提下，自动进行算子融合和生成，提升训练或推理的吞吐量，尤其适合迭代次数多、单步计算量中等的场景。

MLIR后端：通过torch.compile(options={"npu_backend":"mlir"})使能，Inductor-MLIR 是 PyTorch 编译体系对原生 Inductor 后端的扩展升级，在保留 torch.compile 动态图捕获 + 静态图优化 + 高效代码生成的核心逻辑的基础上，借助 MLIR 的多层级、跨架构编译能力，适配多类硬件架构的深度优化需求，显著提升不同算力平台下模型训练与推理的编译灵活性和性能上限。

NPUGraph后端：通过torch.compile(backend="npugraphs")使能，利用NPUGraphs技术，彻底消除NPU任务的启动开销和CPU至NPU同步开销，适合eager模式存在host bound且kernel调用频繁但输入形状固定的场景，整体功能与backend="cudagraphs"一致。

## 使用指导

> [!NOTICE]  
> Inductor后端需安装最新版本的triton-ascend，具体可参考[LINK](https://gitcode.com/Ascend/triton-ascend/blob/master/docs/sources/getting-started/installation.md)。

> MLIR后端需安装最新版本的torch-mlir，获取方式为[LINK](https://repo.oepkgs.net/ascend/pytorch/vllm/torch/)。

接口原型：

```
def compile(model, *, fullgraph = False, dynamic = None, backend = "inductor", mode = None, options = None, disable = False)
```

参数说明：

-   **model**: 必选参数，要编译的模型或者参数。
-   **fullgraph**：可选参数，是否强制整图编译，默认值为False。
-   **dynamic**：可选参数，是否需要动态shape编译，默认值为None。
-   **backend**：可选参数，编译后端，支持inductor和npugraphs，默认值为inductor。
-   **mode**：可选参数，编译模式，目前支持None（默认值）和"reduce-overhead"。
-   **options**：可选参数，编译选项。目前支持以下：
    -   triton.cudagraphs
    -   trace.enabled
    -   enable\_shape\_handling

-   **disable**：可选参数，是否关闭torch.compile能力，默认值为False。

该接口详情可参考原生[torch.compile](https://docs.pytorch.org/docs/stable/generated/torch.compile.html)。

## 使用样例

-   Inductor后端torch.compile\(backend="inductor"\)示例：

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
-   MLIR后端torch.compile\(options={"npu_backend":"mlir"}\)示例：

MLIR使用方式有三种, 任选一种即可调用

1. config导入（torch.compile之前导入）
```
torch._inductor.config.npu_backend == "mlir"
torch.compile(op_calc)(x)
```

2. 环境变量导入（npu初始化之前导入）

```
import os
os.environ['TORCHINDUCTOR_NPU_BACKEND'] = 'mlir'
torch.compile(op_calc)(x)
```
3. options导入
```
torch.compile(op_calc,options={"npu_backend":"mlir"})(x)
```
## 示例

```
import os
# 环境变量调用需要在torch_npu初始化之前
os.environ['TORCHINDUCTOR_NPU_BACKEND'] = 'mlir'

import torch
import torch_npu
from torch._inductor.utils import run_and_get_code
import torch_npu._inductor
import torch
import triton

# config导入在compile执行之前
torch._inductor.config.npu_backend = "mlir"

# 定义模型
def op_calc (x , y):
    return x * y
x = torch.randn((3,), requires_grad=False, dtype=torch.float32, device="npu")
y = torch.randn((3,), requires_grad=False, dtype=torch.float32, device="npu")
std_out = op_calc(x, y)

# options调用，修改compile参数
compile_func = torch.compile(op_calc, options={"npu_backend": "mlir"})
compile_out, codes = run_and_get_code(compile_func,x,y)
print(codes[0])
```
## 输出mlir融合算子
codes 为捕获到的 MLIR 输出代码片段，该代码中包含 call 函数与 benchmark_compiled_model 函数，其中 call 函数内部封装了 MLIR 编译生成的算子逻辑。
```
def call(args):
    arg0_1, arg1_1 = args
    args.clear()
    with torch.npu.utils.device(0):
        torch.npu.set_device(0)
        buf0 = empty_strided((3, ), (1, ), device='npu', dtype=torch.float32)
        stream0 = get_raw_stream(0)
        mlir_fused_mul_0.run(arg0_1, arg1_1, buf0, stream=stream0)
        del arg0_1
        del arg1_1
    return (buf0, )
```
其中mlir_fused_mul_0.run 是 MLIR 编译生成的核心执行接口，用于在指定 NPU 设备和计算流上执行融合乘法算子计算，接收输入张量并将计算结果写入输出张量，是 MLIR 对原始乘法逻辑优化后的底层实现。

-   NPUGraph后端torch.compile\(backend="npugraphs"\)示例：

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

## 约束说明

1.  优化器（optimizer）通常不入图，优化器的step\(\)包含Python侧动态逻辑（如学习率调度、梯度累积、自适应更新规则），难以被静态图捕获。
2.  torch.compile\(backend="npugraphs"\)必须固定输入形状（捕获后无法修改 batch\_size、序列长度等）。torch.compile\(backend="inductor"\)支持动态形状，但会触发重新编译（增加开销），建议尽量固定形状。
3.  使用NPUGraph（aclgraph）时需要判断算子在replay时是否需要更新，如需更新，启用update机制。
4.  仅算子全部为NN算子时，方可使用NPUGraph（aclgraph）。

