# NPUGraph 使用指南

## 简介

NPUGraph是Ascend Extension for PyTorch提供的图优化技术，其核心思想与 [CUDAGraphs](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/) 一致。NPUGraph允许将一系列NPU内核定义并封装为一个单元（即操作图），而非单独启动的一系列操作。它提供了通过单一CPU操作启动多个NPU操作的机制，从而减少了启动开销。

### 工作原理

PyTorch支持使用流捕获构建NPU图，将NPU流置于捕获模式。发送给捕获流的NPU工作实际上不会在NPU上运行，而是被记录在图中。捕获完成后，可以启动该图，按需多次运行NPU工作。每次重放运行相同的内核和相同的参数。对于指针参数，这意味着使用相同的内存地址。通过在每次重放前用新数据填充输入内存（例如来自新批次的数据），你可以在新数据上重跑相同的工作。

### 核心优势

重放图牺牲了典型急切执行的动态灵活性，换取大幅降低的CPU开销。图的参数和内核是固定的，因此图重放跳过了所有参数设置和内核调度层，包括Python、C++ 和驱动的开销。底层重放只需调用底层启动接口，将整个图的工作提交给NPU。重放中的内核在NPU上的执行速度略快，但省略CPU开销是主要优势。

NPUGraph的优势可以通过下图展示：CPU逐个启动一列短核时，CPU启动开销会在核之间造成显著间隙。而使用NPUGraph替代这串核序列，最初需要花更多时间构建图并一次性启动整个图，但后续执行会非常快，因为核间的间隙非常小。当同一操作序列重复多次（例如训练步数非常多）时，差异更为明显。构建和启动图的初始成本将在整个训练迭代次数中摊销。

![NPUGraph优势](../figures/npugraph.png)

### 适用场景

如果你的网络全部或部分是图安全（通常指静态图形和静态控制流），并且你怀疑其运行时间至少有一定的CPU限制，你应该尝试NPUGraph。

**NPUGraph适合以下场景：**

- **CPU受限负载**：包含大量短内核且受CPU启动开销限制的工作负载
- **小批量训练**：小批量大小导致NPU空闲时间多于计算时间的场景
- **输入形状固定**：batch_size、序列长度等参数固定的场景
- **高迭代次数**：迭代次数多的场景（复跑收益更明显）

**NPUGraph不适合以下场景：**

- **动态形状**：输入形状频繁变化的场景
- **动态控制流**：包含动态分支、循环等动态控制流的场景
- **CPU-NPU同步频繁**：需要频繁进行CPU-NPU同步的操作

## API 概述

PyTorch通过底层 `torch_npu.npu.NPUGraph` 类以及两个便捷封装 `torch_npu.npu.graph` 和 `torch_npu.npu.make_graphed_callables` 使能NPUGraph能力。

`torch_npu.npu.graph` 是简单通用的上下文管理器，可在其作用域内捕获NPU操作。在捕获前，需通过运行数次eager迭代来预热待捕获的工作量。预热必须在独立流上进行。由于图在每次重放时读写相同的内存地址，因此必须在捕获期间维持对输入和输出数据张量的长生命周期引用。要对新的输入数据运行图，需先将新数据复制到捕获的输入张量，重放图，然后从捕获的输出张量读取新的输出。

如果整个网络都是捕获安全的，可以捕获并重放整个网络。若网络的部分不适合捕获（例如由于动态控制流、动态形状、CPU同步或必要的CPU端逻辑），可以急切地运行不安全的部分，并使用 `torch_npu.npu.make_graphed_callables` 仅将捕获安全的部分图化。

`make_graphed_callables` 接受可调用对象（函数或 `nn.Module`）并返回图化版本。默认情况下，`make_graphed_callables` 返回的可调用对象具备自动微分感知能力，可直接替换原始函数或 `nn.Module` 用于训练循环。`make_graphed_callables` 内部会创建 `NPUGraph` 对象、运行预热迭代并按需维护静态输入和输出。因此，与 `torch_npu.npu.graph` 不同，你无需手动处理这些细节。

## 使用要点

**Warmup迭代**：捕获前需先在独立Stream上执行数次warmup迭代，使相关算子完成初始化，避免首次执行开销影响图捕获。

**静态张量管理**：由于图在每次replay时均读写相同的内存地址，因此必须在捕获期间维持对输入/输出张量的长生命周期引用。要在新数据上执行图，需将新数据拷贝至捕获时的输入张量，调用replay，再从输出张量读取结果。

**内存池共享**：多个图可共享同一内存池，减少整体内存占用。使用 `graph_pool_handle()` 获取内存池标识符，传递给多个图的 `capture_begin()`。

## 使用示例

### 子图捕获示例

当网络中存在不可捕获部分（如动态控制流、动态形状、CPU同步或必要CPU侧逻辑）时，可将安全部分通过 `torch_npu.npu.make_graphed_callables` 封装为图化可调用对象，其余部分保持eager执行。

```python
import torch
import torch_npu
from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.optim as optim
from itertools import chain

def main():
    # 1. 环境检查：验证 NPU 可用性
    if not torch.npu.is_available():
        print("# NPU 不可用，请在支持 NPU 的环境中运行本示例")
        return
    print(f"# PyTorch 版本：{torch.__version__}")
    print(f"# torch_npu 版本：{torch_npu.__version__}")
    print(f"# NPU 设备数量：{torch.npu.device_count()}")

    # 2. 可复现性设置
    torch.manual_seed(42)
    torch.npu.manual_seed(42)

    # 3. 模型定义与 NPU 迁移
    N, D_in, H, D_out = 640, 4096, 2048, 1024
    module1 = nn.Linear(D_in, H).npu()
    module2 = nn.Linear(H, D_out).npu()
    module3 = nn.Linear(H, D_out).npu()

    loss_fn = nn.MSELoss().npu()
    optimizer = optim.SGD(
        chain(module1.parameters(), module2.parameters(), module3.parameters()),
        lr=0.1
    )

    # 4. 准备捕获用静态张量（requires_grad 状态需与实际输入匹配）
    x = torch.randn(N, D_in, device='npu')  # module1 输入无需梯度
    h = torch.randn(N, H, device='npu', requires_grad=True)  # module2/3 输入需梯度

    # 5. 使用 make_graphed_callables 捕获子图
    print("# 捕获 NPUGraph 子图")
    module1 = torch_npu.npu.make_graphed_callables(module1, (x,))
    module2 = torch_npu.npu.make_graphed_callables(module2, (h,))
    module3 = torch_npu.npu.make_graphed_callables(module3, (h,))
    print("# NPUGraph 子图捕获完成")

    # 6. 准备真实训练数据
    real_inputs = [torch.randn_like(x) for _ in range(10)]
    real_targets = [torch.randn(N, D_out, device='npu') for _ in range(10)]

    # 7. 执行训练迭代（含动态分支）
    print("# 开始 10 次迭代（使用 NPUGraphed Callables）")
    for i, (data, target) in enumerate(zip(real_inputs, real_targets)):
        optimizer.zero_grad(set_to_none=True)

        # 前向：module1 无条件执行
        tmp = module1(data)  # 图化前向

        # 动态分支：根据中间结果选择 module2 或 module3
        # ⚠️ 注意：NPUGraph 要求分支结构在捕获时确定；此处分支仅影响复用哪个图，
        #        各分支内部计算图保持静态，因此安全可用
        if tmp.sum().item() > 0:
            tmp = module2(tmp)  # 图化前向
        else:
            tmp = module3(tmp)  # 图化前向

        loss = loss_fn(tmp, target)
        loss.backward()  # 对应选中模块的图化反向 + module1 反向
        optimizer.step()

        if i == 0 or i == 9:
            param_sum = sum(p.sum().item() for p in chain(
                module1.parameters(), module2.parameters(), module3.parameters()))
            print(f"# 迭代{i+1}: 模型参数总和={param_sum:.6f}, 损失={loss.item():.6f}")

    print("# 所有迭代完成")
    print("# NPUGraphed Callables 功能验证成功")

if __name__ == "__main__":
    main()
```

### 使能方式一：使用 NPUGraph 类

`torch_npu.npu.NPUGraph` 是底层原始类，提供对捕获流程的精细控制。使用时需手动管理Stream、调用 `capture_begin()` 和 `capture_end()`。

```python
import torch
import torch_npu

def graph_capture_simple():
    s = torch_npu.npu.Stream()

    with torch_npu.npu.stream(s):
        a = torch.full((1000,), 1, device="npu")
        g = torch_npu.npu.NPUGraph()
        torch_npu.npu.empty_cache()
        g.capture_begin()
        b = a
        for _ in range(10):
            b = b + 1
        g.capture_end()
    torch_npu.npu.current_stream().wait_stream(s)

    g.replay()

    print(f"b.sum().item() == {b.sum().item()}.")

graph_capture_simple()
```

### 使能方式二：使用 graph 上下文管理器

`torch_npu.npu.graph` 是简单通用的上下文管理器，可在其作用域内捕获NPU操作。相比手动调用 `capture_begin()` 和 `capture_end()`，该方式更加简洁，自动处理Stream同步和缓存清理。

```python
import torch
import torch_npu

def graph_simple():
    a = torch.full((1000,), 1, device="npu")
    g = torch_npu.npu.NPUGraph()
    with torch_npu.npu.graph(g):
        b = a
        for _ in range(10):
            b = b + 1

    g.replay()

    print(f"b.sum().item() == {b.sum().item()}.")

graph_simple()
```



## 约束与注意事项

### 约束说明

1. **静态形状要求**：NPUGraph要求输入形状固定，捕获后无法修改batch_size、序列长度等。若需支持动态形状，建议使用 `torch.compile(backend="inductor")`。

2. **内存地址固定**：重放时使用相同的内存地址，指针参数固定。必须维持对输入/输出张量的长生命周期引用。

3. **无CPU-NPU同步**：捕获和重放期间避免进行CPU-NPU同步操作，否则可能导致图捕获失败。

4. **算子限制**：仅算子全部为NN算子时，方可使用NPUGraph（aclgraph）。

5. **优化器处理**：优化器（optimizer）通常不入图，优化器的 `step()` 包含Python侧动态逻辑（如学习率调度、梯度累积、自适应更新规则），难以被静态图捕获。

6. **动态控制流**：不支持动态控制流（如动态分支、动态循环）。若存在动态控制流，建议使用 `make_graphed_callables` 仅图化安全部分。

### 最佳实践

1. **Warmup迭代**：捕获前必须执行warmup迭代（通常3次），使相关算子完成初始化，避免首次执行开销影响图捕获。

2. **独立Stream**：建议在独立Stream上进行warmup和图捕获，避免与主线程操作相互干扰。

3. **静态张量管理**：维护长生命周期的输入/输出张量引用，重放前将新数据复制到这些静态张量中（使用 `copy_()` 方法）。

4. **最大化图范围**：尽可能扩大图的捕获范围，减少CPU-NPU同步点，提升性能收益。
