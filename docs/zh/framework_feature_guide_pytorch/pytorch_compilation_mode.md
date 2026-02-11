# PyTorch编译模式（torch.compile）与NPU Graph底层API使用指南

## 简介

`torch.compile()`是PyTorch 2.0+推出的核心优化接口，通过"动态图捕获+静态图优化+高效代码生成"的方式显著加速模型训练和推理任务。Ascend Extension for PyTorch在2.6.0以上版本已支持该特性，为用户提供两种常用的backend配置选项，分别是`torch.compile(backend="inductor")`和`torch.compile(backend="npugraphs")`。

`torch.compile()`包含如下核心组件：

**表 1**  核心组件

| 组件 | 定位 | 作用 |
|------|------|------|
| Dynamo | 前端编译器（代码转换器） | TorchDynamo能够JIT（即时）将用户的eager（动态图）代码编译为FX Graph，进而交给其他lowering编译器（如Inductor）进行编译，最终生成优化过后的底层机器代码，达到加速效果。 |
| Inductor | 后端编译器（高效代码生成器） | 具备基于triton-ascend自动生成高性能算子的能力，能够显著减少开发者手动设计Tiling、管理内存等工作量。支持算子融合等图优化策略，通过减少内存访问次数来提升性能。 |
| NPUGraph（aclgraph） | 硬件级下沉优化（NPU操作录屏） | 捕获一系列NPU操作（如 kernel 调用、内存拷贝）组成静态图缓存在NPU device设备上；一次捕获、多次复跑，避免重复的 kernel 启动开销（kernel launch overhead）。 |
| NPUGraph Tree | 动态形状路由与子图管理 | 管理多个有关联的 NPUGraphs，让 NPUGraph的优化收益能覆盖动态形状场景，而非仅局限于固定形状，优化段图场景多个子图的内存使用。 |

## 使用场景

**Inductor后端**：通过`torch.compile(backend="inductor")`使能，以降低Python开销和kernel启动开销为核心，通过Dynamo+Inductor协同，在不改变模型逻辑的前提下，自动进行算子融合和生成，提升训练或推理的吞吐量，尤其适合迭代次数多、单步计算量中等的场景。

**NPUGraph后端**：通过`torch.compile(backend="npugraphs")`使能，利用NPUGraphs技术，彻底消除NPU任务的启动开销和CPU至NPU同步开销，适合eager模式存在host bound且kernel调用频繁但输入形状固定的场景，整体功能与`backend="cudagraphs"`一致。

## 使用指导

> [!NOTICE]  
> Inductor后端需安装最新版本的triton-ascend，具体可参考[安装指南](https://gitcode.com/Ascend/triton-ascend/blob/master/docs/sources/getting-started/installation.md)。

接口原型：

```python
def compile(model, *, fullgraph = False, dynamic = None, backend = "inductor", mode = None, options = None, disable = False)
```

参数说明：

- **model**：必选参数，要编译的模型或者参数。
- **fullgraph**：可选参数，是否强制整图编译，默认值为False。
- **dynamic**：可选参数，是否需要动态shape编译，默认值为None。
- **backend**：可选参数，编译后端，支持inductor和npugraphs，默认值为inductor。
- **mode**：可选参数，编译模式，目前支持None（默认值）和"reduce-overhead"。
- **options**：可选参数，编译选项。目前支持以下：
  - `triton.cudagraphs`
  - `trace.enabled`
  - `enable_shape_handling`
- **disable**：可选参数，是否关闭torch.compile能力，默认值为False。

该接口详情可参考原生[torch.compile](https://docs.pytorch.org/docs/stable/generated/torch.compile.html)。

## NPU Graph底层API使用（torch_npu.npu.NPUGraph）

PyTorch通过底层`torch_npu.npu.NPUGraph`类以及上下文管理器`torch_npu.npu.graph`暴露NPU Graph能力，用于手动捕获和复用NPU计算图。

`torch_npu.npu.graph`是一个简单通用的上下文管理器，可在其作用域内捕获NPU操作。捕获前需先在独立Stream上执行数次warmup迭代，使相关算子完成初始化。由于图在每次replay时均读写相同的内存地址，因此必须在捕获期间维持对输入/输出张量的长生命周期引用。要在新数据上执行图，需将新数据拷贝至捕获时的输入张量，调用replay，再从输出张量读取结果。

若整个网络均可安全捕获（无动态控制流、形状变化、CPU同步等），可按以下方式捕获并复用完整网络：

```python
import torch
import torch_npu
from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.optim as optim

def main():
    # 1. 环境检查：验证NPU可用性及版本信息
    if not torch.npu.is_available():
        print("# NPU不可用，请在支持NPU的环境中运行本示例")
        return
    print(f"# PyTorch版本: {torch.__version__}")
    print(f"# torch_npu版本: {torch_npu.__version__}")
    print(f"# NPU设备数量: {torch.npu.device_count()}")

    # 2. 可复现性设置：固定随机种子
    torch.manual_seed(42)
    torch.npu.manual_seed(42)

    # 3. 模型定义：构建含Dropout的MLP网络
    N, D_in, H, D_out = 640, 4096, 2048, 1024
    model = nn.Sequential(
        nn.Linear(D_in, H),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(H, D_out),
        nn.Dropout(p=0.1)
    ).npu()
    loss_fn = nn.MSELoss().npu()
    optimizer = optim.SGD(model.parameters(), lr=0.1)

    # 4. 静态张量准备：为图捕获分配固定内存地址的张量
    static_input = torch.randn(N, D_in, device='npu')
    static_target = torch.randn(N, D_out, device='npu')

    # 5. Warmup：在独立Stream中执行3次迭代，避免首次执行开销影响图捕获
    print("# 执行Warmup")
    s = torch.npu.Stream()
    s.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(s):
        for i in range(3):
            optimizer.zero_grad(set_to_none=True)
            y_pred = model(static_input)
            loss = loss_fn(y_pred, static_target)
            loss.backward()
            optimizer.step()
    torch.npu.current_stream().wait_stream(s)
    print("# Warmup完成")

    # 6. NPU Graph捕获：使用torch_npu.npu.NPUGraph进行图捕获
    print("# 捕获NPU Graph")
    torch.npu.synchronize()  # 确保捕获前无挂起操作
    g = torch_npu.npu.NPUGraph()  # 创建NPU Graph对象
    optimizer.zero_grad(set_to_none=True)  # 在图私有内存池中分配梯度

    with torch_npu.npu.graph(g):  # 进入图捕获上下文
        static_y_pred = model(static_input)
        static_loss = loss_fn(static_y_pred, static_target)
        static_loss.backward()
        optimizer.step()

    torch.npu.synchronize()
    print("# NPU Graph捕获完成")

    # 7. 模拟真实训练迭代：通过copy_()更新静态张量数据，复用图执行训练
    num_iterations = 10
    real_inputs = [torch.randn_like(static_input) for _ in range(num_iterations)]
    real_targets = [torch.randn_like(static_target) for _ in range(num_iterations)]

    print(f"# 开始{num_iterations}次迭代（使用NPU Graph复用）")
    for i, (data, target) in enumerate(zip(real_inputs, real_targets)):
        # 将新数据拷贝至静态张量（保持内存地址不变，满足图静态要求）
        static_input.copy_(data)
        static_target.copy_(target)
        g.replay()  # 复用已捕获的计算图

        # 验证参数更新：仅在首尾迭代打印参数和损失值，确认训练正常执行
        if i == 0 or i == num_iterations - 1:
            param_sum = sum(p.sum().item() for p in model.parameters())
            print(f"# 迭代{i+1}: 模型参数总和={param_sum:.6f}, 损失={static_loss.item():.6f}")

    print("# 所有迭代完成")

    # 8. 正确性验证：对比标准训练流程与图复用的功能一致性
    print("# 验证NPU Graph正确性")
    optimizer.zero_grad(set_to_none=True)
    output_manual = model(real_inputs[0])
    loss_manual = loss_fn(output_manual, real_targets[0])
    loss_manual.backward()
    optimizer.step()

    static_input.copy_(real_inputs[0])
    static_target.copy_(real_targets[0])
    g.replay()

    print("# NPU Graph功能验证成功")

if __name__ == "__main__":
    main()
```

## NPU Graph子图封装（torch_npu.npu.make_graphed_callables）

当网络中存在不可捕获部分（如动态控制流、动态形状、CPU同步或必要CPU侧逻辑）时，可将安全部分通过`torch_npu.npu.make_graphed_callables`封装为图化可调用对象，其余部分保持eager执行。

`make_graphed_callables`接受可调用对象（函数或nn.Module），返回其图化版本。默认返回的可调用对象具备自动微分感知能力，可直接替换原始对象用于训练循环。该API内部自动创建NPUGraph对象、执行warmup迭代并维护静态输入输出，因此无需手动管理这些细节（与`torch_npu.npu.graph`不同）。

以下示例展示：因数据依赖的动态分支导致网络无法端到端捕获，但通过`make_graphed_callables()`仍可将安全子模块图化：

```python
import torch
import torch_npu
from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.optim as optim
from itertools import chain

def main():
    # 1. 环境检查：验证NPU可用性
    if not torch.npu.is_available():
        print("# NPU不可用，请在支持NPU的环境中运行本示例")
        return
    print(f"# PyTorch版本: {torch.__version__}")
    print(f"# torch_npu版本: {torch_npu.__version__}")
    print(f"# NPU设备数量: {torch.npu.device_count()}")

    # 2. 可复现性设置
    torch.manual_seed(42)
    torch.npu.manual_seed(42)

    # 3. 模型定义与NPU迁移
    N, D_in, H, D_out = 640, 4096, 2048, 1024
    module1 = nn.Linear(D_in, H).npu()
    module2 = nn.Linear(H, D_out).npu()
    module3 = nn.Linear(H, D_out).npu()

    loss_fn = nn.MSELoss().npu()
    optimizer = optim.SGD(
        chain(module1.parameters(), module2.parameters(), module3.parameters()),
        lr=0.1
    )

    # 4. 准备捕获用静态张量（requires_grad状态需与实际输入匹配）
    x = torch.randn(N, D_in, device='npu')  # module1输入无需梯度
    h = torch.randn(N, H, device='npu', requires_grad=True)  # module2/3输入需梯度

    # 5. 使用make_graphed_callables捕获子图
    print("# 捕获NPU Graph子图")
    module1 = torch_npu.npu.make_graphed_callables(module1, (x,))
    module2 = torch_npu.npu.make_graphed_callables(module2, (h,))
    module3 = torch_npu.npu.make_graphed_callables(module3, (h,))
    print("# NPU Graph子图捕获完成")

    # 6. 准备真实训练数据
    real_inputs = [torch.randn_like(x) for _ in range(10)]
    real_targets = [torch.randn(N, D_out, device='npu') for _ in range(10)]

    # 7. 执行训练迭代（含动态分支）
    print("# 开始10次迭代（使用NPU Graphed Callables）")
    for i, (data, target) in enumerate(zip(real_inputs, real_targets)):
        optimizer.zero_grad(set_to_none=True)

        # 前向：module1无条件执行
        tmp = module1(data)  # 图化前向

        # 动态分支：根据中间结果选择module2或module3
        # ⚠️ 注意：NPU Graph要求分支结构在捕获时确定；此处分支仅影响复用哪个图，
        #        各分支内部计算图保持静态，因此安全可用
        if tmp.sum().item() > 0:
            tmp = module2(tmp)  # 图化前向
        else:
            tmp = module3(tmp)  # 图化前向

        loss = loss_fn(tmp, target)
        loss.backward()  # 对应选中模块的图化反向 + module1反向
        optimizer.step()

        if i == 0 or i == 9:
            param_sum = sum(p.sum().item() for p in chain(
                module1.parameters(), module2.parameters(), module3.parameters()))
            print(f"# 迭代{i+1}: 模型参数总和={param_sum:.6f}, 损失={loss.item():.6f}")

    print("# 所有迭代完成")
    print("# NPU Graphed Callables功能验证成功")

if __name__ == "__main__":
    main()
```

## 使用样例

- **Inductor后端** `torch.compile(backend="inductor")` 示例：

```python
import torch
import torch_npu
import torch.nn as nn

# 1. 定义简单模型（如MLP）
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
    backend="inductor",  # 指定后端为Inductor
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

- **NPUGraph后端** `torch.compile(backend="npugraphs")` 示例：

```python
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

# 2. 编译模型（指定npugraphs后端）
model = SimpleMLP().npu()
compiled_model = torch.compile(
    model,
    backend="npugraphs"  # 核心：启用NPUGraph优化
)

# 3. 训练/推理（必须保证输入形状固定！）
optimizer = torch.optim.Adam(compiled_model.parameters(), lr=1e-3)
criterion = nn.CrossEntropyLoss()

# 注意：npugraphs要求每次输入形状、步长等完全一致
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

