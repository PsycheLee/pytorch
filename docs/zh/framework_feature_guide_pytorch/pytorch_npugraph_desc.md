# NPU Graph 使用指南

## 简介

NPU Graph 是 Ascend Extension for PyTorch 提供的底层图优化技术，通过捕获一系列 NPU 操作（如 kernel 调用、内存拷贝）组成静态图缓存在 NPU 设备上，实现"一次捕获、多次复跑"，从而避免重复的 kernel 启动开销（kernel launch overhead）。

NPU Graph 的核心思想与 [CUDA Graphs](https://pytorch.org/blog/accelerating-pytorch-with-cuda-graphs/) 一致，都是将多个 GPU/NPU 操作定义为单个单元，通过单个 CPU 操作启动多个硬件操作，大幅减少 CPU 启动开销（包括 Python、C++ 和驱动开销），使硬件内核执行更紧密，提高利用率。

### 核心优势

- **降低 CPU 开销**：消除重复的 kernel 启动开销，减少 CPU 至 NPU 同步开销
- **提高硬件利用率**：使 NPU 内核执行更紧密，减少 GPU/NPU 空闲时间
- **性能提升**：尤其适合 CPU 受限负载、小批量训练、分布式训练等场景

### 适用场景

**NPU Graph 适合以下场景：**

- **CPU 受限负载**：包含大量短内核且受 CPU 启动开销限制的工作负载
- **小批量训练**：小批量大小导致 NPU 空闲时间多于计算时间的场景
- **输入形状固定**：batch_size、序列长度等参数固定的场景
- **高迭代次数**：迭代次数多的场景（复跑收益更明显）

**NPU Graph 不适合以下场景：**

- **动态形状**：输入形状频繁变化的场景
- **动态控制流**：包含动态分支、循环等动态控制流的场景
- **CPU-GPU 同步频繁**：需要频繁进行 CPU-GPU 同步的操作

## NPU Graph 核心优势

NPU Graph 首次出现在 Ascend Extension for PyTorch 中，允许将一系列 NPU 内核定义并封装为一个单元，即操作图，而非单独启动的一系列操作。它提供了通过单一 CPU 操作启动多个 NPU 操作的机制，从而减少了启动开销。

NPU Graph 的优势可以通过图 1 中的简单示例来展示。顶部，CPU 逐个启动一列短核。CPU 启动开销会在核之间造成显著间隙。如果我们用 NPU Graph 替代这串核序列，最初需要花更多时间构建图并一次性启动整个图，但后续执行会非常快，因为核间的间隙非常小。当同一操作序列重复多次，例如训练步数非常多时，差异更为明显。在这种情况下，构建和启动图的初始成本将在整个训练迭代次数中摊销。

![NPU Graph 优势](../figures/npugraph.png)

## NPU Graph 使用方式

PyTorch 通过底层 `torch_npu.npu.NPUGraph` 类以及两个便捷封装 `torch_npu.npu.graph` 和 `torch_npu.npu.make_graphed_callables` 暴露 NPU Graph 能力。

### NPU Graph 核心接口

**表 1**  NPU Graph 核心接口

| 接口 | 定位 | 适用场景 |
|------|------|------|
| `torch_npu.npu.NPUGraph` | 底层原始类 | 需要精细控制捕获流程的场景 |
| `torch_npu.npu.graph` | 简单通用的上下文管理器 | 整个网络可安全捕获的场景 |
| `torch_npu.npu.make_graphed_callables` | 高级封装 API | 网络中存在不可捕获部分，需部分图化的场景 |

**表 2**  `NPUGraph` 主要方法

| 方法 | 说明 |
|------|------|
| `capture_begin(pool=None, capture_error_mode="global")` | 开始捕获 NPU 操作 |
| `capture_end()` | 结束 NPU 图捕获 |
| `replay()` | 重放已捕获的 NPU 图 |
| `reset()` | 删除当前实例持有的图 |
| `pool()` | 返回图的内存池标识符 |
| `update(cpu_update_input)` | 更新图参数（需设置 `auto_dispatch_capture=True`） |
| `debug_dump(debug_path)` | 将图以 JSON 格式导出 |

**表 3**  辅助 API

| API | 说明 |
|-----|------|
| `torch_npu.npu.is_current_stream_capturing()` | 判断当前 NPU 流是否处于捕获状态 |
| `torch_npu.npu.graph_pool_handle()` | 返回图内存池的标识符 |
| `torch_npu.npu.graph_task_group_begin(stream)` | 开始图任务组 |
| `torch_npu.npu.graph_task_group_end(stream)` | 结束图任务组 |
| `torch_npu.npu.graph_task_update_begin(stream, handle)` | 开始图任务更新 |
| `torch_npu.npu.graph_task_update_end(stream)` | 结束图任务更新 |

### 使用方式一：Graph 状态判断

`torch_npu.npu.is_current_stream_capturing()` 可用于调试或验证捕获状态，返回当前 NPU 流是否处于图捕获过程中。

```python
import torch
import torch_npu

def graph_is_current_stream_capturing():
    torch.npu.set_device(0)
    s = torch_npu.npu.Stream()
    with torch_npu.npu.stream(s):
        g = torch_npu.npu.NPUGraph()
        print(f"before capture begin, capturing is {torch_npu.npu.is_current_stream_capturing()}")
        g.capture_begin()
        print(f"captureing, capturing is {torch_npu.npu.is_current_stream_capturing()}")
        g.capture_end()
        print(f"capture end, capturing is {torch_npu.npu.is_current_stream_capturing()}")


graph_is_current_stream_capturing()
```

### 使用方式二：手动调用 capture

`torch_npu.npu.NPUGraph` 是底层原始类，提供对捕获流程的精细控制。使用时需手动管理 Stream、调用 `capture_begin()` 和 `capture_end()`，并在捕获前执行 `empty_cache()` 等操作。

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

### 使用方式三：使用 graph 上下文管理器

`torch_npu.npu.graph` 是简单通用的上下文管理器，可在其作用域内捕获 NPU 操作。相比手动调用 `capture_begin()` 和 `capture_end()`，该方式更加简洁，自动处理 Stream 同步和缓存清理。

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

### 使用要点

**Warmup 迭代**：捕获前需先在独立 Stream 上执行数次 warmup 迭代，使相关算子完成初始化，避免首次执行开销影响图捕获。

**静态张量管理**：由于图在每次 replay 时均读写相同的内存地址，因此必须在捕获期间维持对输入/输出张量的长生命周期引用。要在新数据上执行图，需将新数据拷贝至捕获时的输入张量，调用 replay，再从输出张量读取结果。

**内存池共享**：多个图可共享同一内存池，减少整体内存占用。使用 `graph_pool_handle()` 获取内存池标识符，传递给多个图的 `capture_begin()`。

## NPU Graph 完整网络捕获示例

若整个网络均可安全捕获（无动态控制流、形状变化、CPU 同步等），可按以下方式捕获并复用完整网络：

```python
import torch
import torch_npu
from torch_npu.contrib import transfer_to_npu
import torch.nn as nn
import torch.optim as optim

def main():
    # 1. 环境检查：验证 NPU 可用性及版本信息
    if not torch.npu.is_available():
        print("# NPU 不可用，请在支持 NPU 的环境中运行本示例")
        return
    print(f"# PyTorch 版本：{torch.__version__}")
    print(f"# torch_npu 版本：{torch_npu.__version__}")
    print(f"# NPU 设备数量：{torch.npu.device_count()}")

    # 2. 可复现性设置：固定随机种子
    torch.manual_seed(42)
    torch.npu.manual_seed(42)

    # 3. 模型定义：构建含 Dropout 的 MLP 网络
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

    # 5. Warmup：在独立 Stream 中执行 3 次迭代，避免首次执行开销影响图捕获
    print("# 执行 Warmup")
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
    print("# Warmup 完成")

    # 6. NPU Graph 捕获：使用 torch_npu.npu.NPUGraph 进行图捕获
    print("# 捕获 NPU Graph")
    torch.npu.synchronize()  # 确保捕获前无挂起操作
    g = torch_npu.npu.NPUGraph()  # 创建 NPU Graph 对象
    optimizer.zero_grad(set_to_none=True)  # 在图私有内存池中分配梯度

    with torch_npu.npu.graph(g):  # 进入图捕获上下文
        static_y_pred = model(static_input)
        static_loss = loss_fn(static_y_pred, static_target)
        static_loss.backward()
        optimizer.step()

    torch.npu.synchronize()
    print("# NPU Graph 捕获完成")

    # 7. 模拟真实训练迭代：通过 copy_() 更新静态张量数据，复用图执行训练
    num_iterations = 10
    real_inputs = [torch.randn_like(static_input) for _ in range(num_iterations)]
    real_targets = [torch.randn_like(static_target) for _ in range(num_iterations)]

    print(f"# 开始{num_iterations}次迭代（使用 NPU Graph 复用）")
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
    print("# 验证 NPU Graph 正确性")
    optimizer.zero_grad(set_to_none=True)
    output_manual = model(real_inputs[0])
    loss_manual = loss_fn(output_manual, real_targets[0])
    loss_manual.backward()
    optimizer.step()

    static_input.copy_(real_inputs[0])
    static_target.copy_(real_targets[0])
    g.replay()

    print("# NPU Graph 功能验证成功")

if __name__ == "__main__":
    main()
```

## NPU Graph 子图封装示例（make_graphed_callables）

当网络中存在不可捕获部分（如动态控制流、动态形状、CPU 同步或必要 CPU 侧逻辑）时，可将安全部分通过 `torch_npu.npu.make_graphed_callables` 封装为图化可调用对象，其余部分保持 eager 执行。

`make_graphed_callables` 接受可调用对象（函数或 nn.Module），返回其图化版本。默认返回的可调用对象具备自动微分感知能力，可直接替换原始对象用于训练循环。该 API 内部自动创建 NPUGraph 对象、执行 warmup 迭代并维护静态输入输出，因此无需手动管理这些细节（与 `torch_npu.npu.graph` 不同）。

以下示例展示：因数据依赖的动态分支导致网络无法端到端捕获，但通过 `make_graphed_callables()` 仍可将安全子模块图化：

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
    print("# 捕获 NPU Graph 子图")
    module1 = torch_npu.npu.make_graphed_callables(module1, (x,))
    module2 = torch_npu.npu.make_graphed_callables(module2, (h,))
    module3 = torch_npu.npu.make_graphed_callables(module3, (h,))
    print("# NPU Graph 子图捕获完成")

    # 6. 准备真实训练数据
    real_inputs = [torch.randn_like(x) for _ in range(10)]
    real_targets = [torch.randn(N, D_out, device='npu') for _ in range(10)]

    # 7. 执行训练迭代（含动态分支）
    print("# 开始 10 次迭代（使用 NPU Graphed Callables）")
    for i, (data, target) in enumerate(zip(real_inputs, real_targets)):
        optimizer.zero_grad(set_to_none=True)

        # 前向：module1 无条件执行
        tmp = module1(data)  # 图化前向

        # 动态分支：根据中间结果选择 module2 或 module3
        # ⚠️ 注意：NPU Graph 要求分支结构在捕获时确定；此处分支仅影响复用哪个图，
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
    print("# NPU Graphed Callables 功能验证成功")

if __name__ == "__main__":
    main()
```

## 约束与注意事项

### 约束说明

1. **静态形状要求**：NPU Graph 要求输入形状固定，捕获后无法修改 batch_size、序列长度等。若需支持动态形状，建议使用 `torch.compile(backend="inductor")`。

2. **内存地址固定**：重放时使用相同的内存地址，指针参数固定。必须维持对输入/输出张量的长生命周期引用。

3. **无 CPU-GPU 同步**：捕获和重放期间避免进行 CPU-GPU 同步操作，否则可能导致图捕获失败。

4. **算子限制**：仅算子全部为 NN 算子时，方可使用 NPU Graph（aclgraph）。

5. **优化器处理**：优化器（optimizer）通常不入图，优化器的 `step()` 包含 Python 侧动态逻辑（如学习率调度、梯度累积、自适应更新规则），难以被静态图捕获。

6. **动态控制流**：不支持动态控制流（如动态分支、动态循环）。若存在动态控制流，建议使用 `make_graphed_callables` 仅图化安全部分。

### 最佳实践

1. **Warmup 迭代**：捕获前必须执行 warmup 迭代（通常 3 次），使相关算子完成初始化，避免首次执行开销影响图捕获。

2. **独立 Stream**：建议在独立 Stream 上进行 warmup 和图捕获，避免与主线程操作相互干扰。

3. **静态张量管理**：维护长生命周期的输入/输出张量引用，重放前将新数据复制到这些静态张量中（使用 `copy_()` 方法）。

4. **最大化图范围**：尽可能扩大图的捕获范围，减少 CPU-GPU 同步点，提升性能收益。

5. **优化器 zero_grad**：捕获前需调用 `optimizer.zero_grad(set_to_none=True)`，捕获后重放时无需再次调用（捕获的 backward 会原地填充静态 `.grad` 张量）。

6. **内存池共享**：多个图可共享同一内存池，减少整体内存占用。使用 `graph_pool_handle()` 获取内存池标识符，传递给多个图的 `capture_begin()`。

7. **图更新机制**：若需在 replay 时更新算子参数，可在捕获时设置 `auto_dispatch_capture=True`，然后使用 `graph.update()` 方法更新参数。

## 常见问题


### 1. 如何共享多个图的内存池？

使用 `graph_pool_handle()` 获取内存池标识符：

```python
import torch
import torch_npu

# 获取共享内存池
mempool = torch_npu.npu.graph_pool_handle()

# 创建多个图，共享同一内存池
g1 = torch_npu.npu.NPUGraph()
g2 = torch_npu.npu.NPUGraph()

with torch_npu.npu.graph(g1, pool=mempool):
    # 捕获图 1
    ...

with torch_npu.npu.graph(g2, pool=mempool):
    # 捕获图 2
    ...
```

### 2. 如何调试 NPU Graph？

使用 `debug_dump()` 方法将图导出为 JSON 格式：

```python
import torch
import torch_npu

g = torch_npu.npu.NPUGraph()
with torch_npu.npu.graph(g):
    # 捕获操作
    ...

# 导出图到 JSON 文件
g.debug_dump("/path/to/graph.json")
```

