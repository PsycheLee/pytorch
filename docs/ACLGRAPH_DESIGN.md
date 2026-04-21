# ACLGraph 设计与实现

## 第 1 章 背景与动机

### 1.1 GPU/NPU 训练推理中的 host 开销问题

在 PyTorch 默认的 eager 执行模式下，每次前向传播仍需经过 Python 解释器（Python interpreter）逐行执行算子调用、框架运行时进行算子调度（operator dispatch）与内存分配，最终由驱动将 kernel 提交至硬件执行队列。这一完整路径——Python 解释器 → 框架调度 → 驱动提交——在每次推理中重复发生，即使算子序列与输入形状完全相同。

当单个算子的实际计算量较小时，host 侧的调度耗时在端到端耗时占比尤为突出。针对上述问题，NVIDIA 在 CUDA 10 中引入了 CUDAGraph 机制。其核心思想为"一次录制、多次重放"（capture once, replay many）：在首次执行时，框架将整个算子调用序列录制（capture）为一张可执行图（executable graph）；后续推理时，host 仅需发起一次图启动（graph launch）即可触发图中全部 kernel 按序执行，完全绕过逐算子的 Python 解释、框架调度与驱动提交环节。其核心是通过减少host下发时间，提升端到端性能。

图1

### 1.2 架构总览

ACLGraph 子系统的分层架构如下图所示。左侧为主栈（自顶向下 6 层），右侧为跨层协作的关键支持模块。

![ACLGraph 技术栈架构总览](diagrams/architecture_overview.png)

**图 1-1: ACLGraph 在 torch_npu 技术栈中的位置**

主栈六层职责：

| 层 | 关键文件 / 类 | 职责 |
|---|---|---|
| ① 用户 API | `torch.compile` / `NPUGraph` / `make_graphed_callables` | 两条入口：Compile 模式（Inductor 自动切图）与 Eager 模式（手动 capture/replay）|
| ② torch_npu Python | `graphs.py`、`_graph_tree.py` | 提供 `NPUGraph`/`graph` 上下文；`NPUGraphTreeManager` 管理 compile 模式下的多子图树 |
| ③ Pybind 绑定 | `ccsrc/pybind/Graph.cpp` | 将 `_NPUGraph` 暴露给 Python，完成 Stream / MempoolId / GeneratorState 类型转换 |
| ④ C++ 核心 | `ccsrc/npu/NPUGraph.h/.cpp` | `class NPUGraph` 持有 `aclmdlRI` 句柄，封装 `captureBegin/End`、`replay`、`updateFromGraph` 等 |
| ⑤ CANN ACL RI | `aclmdlRICaptureBegin/End`、`aclmdlRIExecuteAsync`、`aclmdlRIUpdate` 等 | 外部系统边界，等价于 CUDA 的 `cudaStreamBeginCapture`/`cudaGraphLaunch` |
| ⑥ NPU 硬件 | AI Core 执行队列 | `aclmdlRIExecuteAsync` 一次提交整张图，host 侧仅一次驱动调用触发全部 kernel |

图右侧四个支持模块沿虚线连到各自作用的层：**Inductor**（切图并挂到 Compile 入口与 `NPUGraphTreeManager`）、**PrivatePool/NPUCachingAllocator**（capture 期间接管设备分配，见第 5 章）、**Generator/PhiloxNpuState**（保证 capture/replay 下随机算子确定性）、**Graph Update/Multi-Stream**（`aclmdlRIUpdate` 就地换参与多流 capture，见第 3、4 章）。

同一条竖向主栈同时承载 capture 与 replay 两种方向的调用：capture 时层层下沉把算子序列与地址固化进 `aclmdlRI` 图句柄；replay 时同样的调用链触发 NPU 按录制序列执行。

---

## 第 2 章 ACLGraph 基础接口

### 2.1 设计目标

ACLGraph 基础接口的核心设计目标是对上层提供与 CUDAGraph 一致的 capture/replay API，使得用户无需感知底层 CANN ACL RI 接口的差异。Python 层的 `NPUGraph` 类继承自 C++ 通过 pybind 导出的 `_NPUGraph`，提供 `capture_begin`、`capture_end`、`replay`、`reset`、`pool` 等方法；`graph` 上下文管理器（context manager）封装了同步、缓存清理、流切换与 capture 生命周期管理，用户仅需在 `with` 块中执行算子即可完成录制。整个接口体系的调用语义与 `torch.cuda.CUDAGraph` / `torch.cuda.graph` 保持对齐，便于 GPU 代码向 NPU 迁移。

### 2.2 Capture-Replay 时序

下图展示了一次完整的 capture → replay 流程中各组件间的交互时序。

```mermaid
sequenceDiagram
    participant User
    participant graph as graph(Python)
    participant NPUGraph as NPUGraph(Python)
    participant _NPUGraph as _NPUGraph(C++)
    participant ACL_RI as ACL RI
    participant Allocator as CachingAllocator

    User->>graph: with graph(g, stream=s)
    graph->>graph: synchronize() + empty_cache()
    graph->>graph: stream_ctx.__enter__()
    graph->>NPUGraph: capture_begin(pool, capture_error_mode)
    NPUGraph->>_NPUGraph: capture_begin(pool, mode, report_shape=True)
    _NPUGraph->>Allocator: beginAllocateToPool(dev, mempool_id_, filter)
    _NPUGraph->>Allocator: HostAllocator::begin_allocate_to_pool(mempool_id_)
    _NPUGraph->>ACL_RI: AclmdlRICaptureBegin(stream, mode)
    ACL_RI-->>_NPUGraph: capture started
    _NPUGraph->>ACL_RI: AclmdlRICaptureGetInfo → model_ri_

    Note over User, ACL_RI: 算子录制阶段：用户代码在 with 块中执行算子

    User->>graph: 退出 with 块
    graph->>NPUGraph: capture_end()
    NPUGraph->>_NPUGraph: capture_end()
    _NPUGraph->>ACL_RI: AclmdlRICaptureEnd(stream) → model_ri
    _NPUGraph->>Allocator: endAllocateToPool(dev, mempool_id_)
    _NPUGraph->>Allocator: HostAllocator::end_allocate_to_pool(mempool_id_)
    _NPUGraph-->>NPUGraph: has_graph_exec_ = true
    graph->>graph: stream_ctx.__exit__()

    User->>NPUGraph: g.replay()
    NPUGraph->>_NPUGraph: replay()
    _NPUGraph->>ACL_RI: AclmdlRIExecuteAsync(model_ri_, stream)
    ACL_RI-->>_NPUGraph: 图异步执行完成
```

**图 2-1: ACLGraph capture → replay 完整时序**

### 2.3 核心类关系

```mermaid
classDiagram
    class _NPUGraph_CPP {
        <<C++ / c10_npu::NPUGraph>>
        #aclmdlRI model_ri_
        #bool has_graph_exec_
        #CaptureId_t capture_id_
        #MempoolId_t mempool_id_
        #NPUStream capture_stream_
        #int capture_dev_
        #flat_hash_map captured_generator_states_
        +capture_begin(pool, mode, report_shape)
        +capture_end()
        +replay()
        +reset()
        +pool() MempoolId_t
        +debug_dump(path)
        +super_kernel_optimize(options)
        +register_generator_state(state)
    }

    class _NPUGraph_Pybind {
        <<pybind / _NPUGraph>>
        Python 可见的 C++ 绑定类
    }

    class NPUGraph {
        <<Python / graphs.py>>
        +graph_dispatch_mode: _GraphDispatchMode
        +auto_dispatch_capture: bool
        +capture_begin(pool, capture_error_mode)
        +capture_end()
        +replay()
        +reset()
        +pool()
        +update(cpu_update_input)
        +debug_dump(debug_path)
        +super_kernel_optimize(opts, dbg)
    }

    class graph_ctx {
        <<Python / graphs.py / graph>>
        +npu_graph: NPUGraph
        +capture_stream: Stream
        +pool: tuple
        +capture_error_mode: str
        +__enter__()
        +__exit__()
    }

    class make_graphed_callables {
        <<Python / graphs.py / function>>
        将 callable 包装为 graph 化版本
    }

    _NPUGraph_CPP <|-- _NPUGraph_Pybind : pybind 导出
    _NPUGraph_Pybind <|-- NPUGraph : 继承
    graph_ctx --> NPUGraph : 持有引用
    make_graphed_callables --> NPUGraph : 内部创建
    make_graphed_callables --> graph_ctx : 内部使用
```

**图 2-2: ACLGraph 核心类关系**

Python 层的 `NPUGraph` 继承自 pybind 导出的 `_NPUGraph`（对应 C++ `c10_npu::NPUGraph`），在继承基础上增加了 `graph_dispatch_mode`（用于图更新机制，详见第 3 章）和 `auto_dispatch_capture` 标志。`graph` 是上下文管理器，持有 `NPUGraph` 实例的引用，负责 capture 生命周期的编排。`make_graphed_callables` 是工厂函数，内部创建 `NPUGraph` 实例并通过 `graph` 上下文管理器完成前向与反向图的录制。

C++ 层 `c10_npu::NPUGraph` 的关键成员：`model_ri_` 为 ACL RI 图句柄，capture 完成后用于 replay；`mempool_id_` 标识图的私有内存池，支持多图间共享；`capture_stream_` 记录 capture 时所在的流；`captured_generator_states_` 保存 capture 期间的随机数生成器状态，确保 replay 时随机数序列的确定性。

### 2.4 核心接口一览

| 接口 | 所在文件 | 作用 |
|---|---|---|
| `graph_pool_handle()` | `torch_npu/npu/graphs.py` | 返回一个不透明的内存池标识符（`MempoolId_t`），可传入 `capture_begin` 的 `pool` 参数以实现多图共享同一内存池 |
| `NPUGraph.capture_begin(pool, capture_error_mode)` | `torch_npu/npu/graphs.py` | 在当前流上启动图录制；设置私有内存池、注册生成器状态、调用 `AclmdlRICaptureBegin` |
| `NPUGraph.capture_end()` | `torch_npu/npu/graphs.py` | 结束图录制；调用 `AclmdlRICaptureEnd`、恢复分配器状态、记录生成器增量 |
| `NPUGraph.replay()` | `torch_npu/npu/graphs.py` | 重放已录制的图；通过 `AclmdlRIExecuteAsync` 将 `model_ri_` 提交至当前流 |
| `NPUGraph.reset()` | `torch_npu/npu/graphs.py` | 销毁图实例持有的 `model_ri_`，释放对应的私有内存池 |
| `NPUGraph.pool()` | `torch_npu/npu/graphs.py` | 返回当前图的 `mempool_id_`，可供其他图通过 `pool` 参数共享该内存池 |
| `graph(npu_graph, pool, stream, capture_error_mode)` | `torch_npu/npu/graphs.py` | 上下文管理器，封装 synchronize → empty_cache → 流切换 → capture_begin/capture_end 的完整流程 |
| `make_graphed_callables(callables, sample_args, ...)` | `torch_npu/npu/graphs.py` | 将 callable（函数或 `nn.Module`）包装为 graph 化版本，自动录制前向与反向图并返回可直接替换原始 callable 的包装对象 |
| `graph_task_group_begin(stream)` | `torch_npu/npu/graphs.py` | 在指定流上标记任务组起点，用于图更新机制中的算子粒度录制 |
| `graph_task_group_end(stream)` | `torch_npu/npu/graphs.py` | 结束任务组标记并返回 `NPUTaskGroupHandle`，用于后续 `graph_task_update_begin` |
| `graph_task_update_begin(stream, handle)` | `torch_npu/npu/graphs.py` | 在指定流上开始对已录制任务组的参数更新 |
| `graph_task_update_end(stream)` | `torch_npu/npu/graphs.py` | 结束任务组参数更新 |
| `is_current_stream_capturing()` | `torch_npu/npu/graphs.py` | 查询当前流是否处于图录制状态，返回布尔值 |

### 2.5 基本用法

以下示例展示了 ACLGraph 的最小使用模式：在非默认流上通过 `graph` 上下文管理器录制算子调用，随后通过 `replay` 重放。

```python
import torch
import torch_npu

# 准备输入（静态张量，地址在 replay 间保持不变）
x = torch.randn(64, 128, device="npu")

# 创建 NPUGraph 实例与非默认流
g = torch_npu.npu.NPUGraph()
s = torch_npu.npu.Stream()

# Warmup：确保惰性初始化完成
with torch_npu.npu.stream(s):
    y = x @ x.t()

torch_npu.npu.synchronize()

# Capture
with torch_npu.npu.graph(g, stream=s):
    y = x @ x.t()

# Replay（可多次调用，每次跳过 host 侧调度）
g.replay()

# 更新输入并重放
x.copy_(torch.randn(64, 128, device="npu"))
g.replay()
```

需注意以下约束：capture 必须在非默认流上进行；capture 期间的所有张量分配地址在后续 replay 中被复用，因此输入张量应通过 `copy_` 原地更新而非重新分配；capture 期间不得执行 CPU-NPU 同步操作。

---

## 第 3 章 图更新机制（Graph Update）

### 3.1 概述

ACLGraph 的 capture-replay 语义要求图中所有算子的参数地址在录制后保持不变。当推理场景中部分算子的参数（如注意力掩码、位置编码等）需要在不同 replay 之间发生变化时，完整地重新录制整张图将引入不可忽视的开销。图更新（Graph Update）机制解决该问题：在不销毁和重建图的前提下，对图中特定算子的参数进行局部替换。

该机制的基础是 **task_group 粒度录制**。在 capture 阶段，每个算子的执行被 `graph_task_group_begin` / `graph_task_group_end` 包裹，从而将该算子的 kernel 提交记录为一个独立的任务组（task group），并获得一个 `NPUTaskGroupHandle`。在后续的 update 阶段，通过 `graph_task_update_begin(handle)` 打开对应任务组的更新上下文，修改参数后重新执行该算子（此时算子在更新流上重放，底层驱动将新参数写入图中对应位置），再由 `graph_task_update_end` 关闭更新上下文。整个过程不涉及图的重新录制，仅替换目标算子的参数。

### 3.2 Capture 与 Update 交互时序

下图展示了 capture 阶段的 task_group 粒度录制，以及 update 阶段对已录制任务组进行参数替换的完整交互流程。

```mermaid
sequenceDiagram
    participant User
    participant NPUGraph as NPUGraph(Python)
    participant DispatchMode as _GraphDispatchMode
    participant ACL_RI as ACL RI
    participant UpdateStream as update_stream

    Note over User, ACL_RI: Capture 阶段（auto_dispatch_capture=True）

    User->>NPUGraph: with graph(g, auto_dispatch_capture=True)
    NPUGraph->>DispatchMode: __enter__()（激活 TorchDispatchMode）

    User->>DispatchMode: 执行算子 op_1(*args, **kwargs)
    DispatchMode->>DispatchMode: handler = _NPU_GRAPH_OP_HANDLERS[op_name]
    DispatchMode->>DispatchMode: handler.prepare_capture(func, args, kwargs)
    DispatchMode->>ACL_RI: graph_task_group_begin(stream)
    DispatchMode->>ACL_RI: actual_func(*args, **kwargs)
    ACL_RI-->>DispatchMode: result
    DispatchMode->>ACL_RI: handle_1 = graph_task_group_end(stream)
    DispatchMode->>DispatchMode: 创建 _GraphDispatchRecord(handle_1, args, kwargs, func)
    DispatchMode-->>User: result

    User->>DispatchMode: 执行算子 op_2(*args, **kwargs)
    DispatchMode->>ACL_RI: graph_task_group_begin(stream)
    DispatchMode->>ACL_RI: actual_func(*args, **kwargs)
    DispatchMode->>ACL_RI: handle_2 = graph_task_group_end(stream)
    DispatchMode->>DispatchMode: 创建 _GraphDispatchRecord(handle_2, ...)
    DispatchMode-->>User: result

    User->>NPUGraph: 退出 with 块
    NPUGraph->>DispatchMode: __exit__()

    Note over User, UpdateStream: Update 阶段

    User->>NPUGraph: g.update(cpu_update_input)
    NPUGraph->>DispatchMode: update_capture_record(cpu_update_input)

    loop 遍历每个 record 与对应的 update_input
        DispatchMode->>ACL_RI: graph_task_update_begin(update_stream, record.handle)
        DispatchMode->>DispatchMode: 更新 record.kwargs 与 record.args
        DispatchMode->>ACL_RI: record.op_cache_entry(*record.args, **record.kwargs)
        DispatchMode->>ACL_RI: graph_task_update_end(update_stream)
        DispatchMode->>DispatchMode: record.event.record(update_stream)
    end

    DispatchMode-->>NPUGraph: 更新完成
    NPUGraph-->>User: 返回

    User->>NPUGraph: g.replay()
    NPUGraph->>ACL_RI: AclmdlRIExecuteAsync(model_ri_, stream)
```

**图 3-1: Graph Update capture 与 update 交互时序**

时序说明：capture 阶段通过设置 `auto_dispatch_capture=True`，`graph` 上下文管理器在 `__enter__` 中激活 `_GraphDispatchMode`。此后每个算子调用经过 `__torch_dispatch__` 拦截，被 `graph_task_group_begin` / `graph_task_group_end` 包裹为独立任务组，同时生成 `_GraphDispatchRecord` 记录该算子的 handle、参数引用和可调用对象。update 阶段在独立的 `update_stream` 上执行：逐条遍历 dispatch record，通过 `graph_task_update_begin` 打开任务组更新上下文，将新参数写入 record 后重新执行算子，最后由 `graph_task_update_end` 关闭更新上下文。更新完成后，后续 `replay()` 将使用更新后的参数执行整张图。

### 3.3 核心类结构

```mermaid
classDiagram
    class _GraphDispatchMode {
        <<Python / TorchDispatchMode>>
        +tensor_schema_name: dict（类变量）
        +update_stream: Stream（类变量）
        +graph_dispatch_records: list
        +__torch_dispatch__(func, types, args, kwargs)
        +update_schema(name, schema)
        +update_capture_record(cpu_update_input)
        -_append_dispatch_record(event, handle, args, kwargs, func, handler_cls)
    }

    class _GraphDispatchRecord {
        <<dataclass>>
        +event: ExternalEvent
        +handle: NPUTaskGroupHandle
        +kwargs: Dict
        +args: List
        +op_cache_entry: callable
    }

    class NPUTaskGroupHandle {
        <<C++ / pybind>>
        +task_group: aclrtTaskGrp
    }

    class NPUGraph {
        <<Python / graphs.py>>
        +graph_dispatch_mode: _GraphDispatchMode
        +auto_dispatch_capture: bool
        +update(cpu_update_input)
        +capture_begin(pool, capture_error_mode)
        +capture_end()
        +replay()
    }

    class graph_ctx {
        <<Python / graph 上下文管理器>>
        +auto_dispatch_capture: bool
        +__enter__()
        +__exit__()
    }

    NPUGraph *-- _GraphDispatchMode : 持有
    _GraphDispatchMode o-- _GraphDispatchRecord : graph_dispatch_records 列表
    _GraphDispatchRecord --> NPUTaskGroupHandle : handle 字段
    graph_ctx --> NPUGraph : 持有引用
    graph_ctx --> _GraphDispatchMode : __enter__ 中激活
```

**图 3-2: 图更新机制核心类关系**

类结构说明：`NPUGraph` 在初始化时创建 `_GraphDispatchMode` 实例。当 `graph` 上下文管理器的 `auto_dispatch_capture` 参数为 `True` 时，`__enter__` 中将 `_GraphDispatchMode` 作为 `TorchDispatchMode` 激活，使得后续所有算子调用经过 `__torch_dispatch__` 拦截。`__torch_dispatch__` 为每个已注册的算子生成 `_GraphDispatchRecord`，其中 `handle` 字段保存 `NPUTaskGroupHandle`（由 `graph_task_group_end` 返回），`op_cache_entry` 保存算子的可调用对象，`args` 和 `kwargs` 分别以弱引用（NPU 张量）或深拷贝（非张量参数）的形式保存参数快照。`NPUGraph.update()` 方法委托 `_GraphDispatchMode.update_capture_record()` 遍历所有 record 执行参数替换。

### 3.4 核心接口

| 接口 | 所在层 | 签名 | 作用 |
|---|---|---|---|
| `graph_task_group_begin` | Python / C++ | `graph_task_group_begin(stream)` | 在指定流上标记任务组起点；C++ 层调用 `AclmdlRICaptureTaskGrpBegin` |
| `graph_task_group_end` | Python / C++ | `graph_task_group_end(stream) → NPUTaskGroupHandle` | 结束任务组标记，返回 `NPUTaskGroupHandle`（封装 `aclrtTaskGrp`）；C++ 层调用 `AclmdlRICaptureTaskGrpEnd` |
| `graph_task_update_begin` | Python / C++ | `graph_task_update_begin(stream, handle)` | 在指定流上开始对 `handle` 标识的任务组进行参数更新；C++ 层调用 `AclmdlRICaptureTaskUpdateBegin` |
| `graph_task_update_end` | Python / C++ | `graph_task_update_end(stream)` | 结束任务组参数更新；C++ 层调用 `AclmdlRICaptureTaskUpdateEnd` |
| `_GraphDispatchMode.__torch_dispatch__` | Python | `__torch_dispatch__(func, types, args, kwargs)` | 拦截算子调用，通过 handler 进行预处理，包裹 `task_group_begin/end`，生成 dispatch record |
| `_GraphDispatchMode.update_capture_record` | Python | `update_capture_record(cpu_update_input)` | 遍历 dispatch record 列表，在 `update_stream` 上逐条执行参数替换与算子重放 |
| `NPUGraph.update` | Python | `update(cpu_update_input)` | 对外入口；校验 `auto_dispatch_capture` 标志后委托 `update_capture_record` |

### 3.5 使用示例

以下示例展示了 capture → replay → update → replay 的完整流程。

```python
import torch
import torch_npu

# 准备输入
x = torch.randn(4, 8, device="npu")
mask = torch.ones(4, 4, device="npu")

# 创建 NPUGraph 实例
g = torch_npu.npu.NPUGraph()
s = torch_npu.npu.Stream()

# Warmup
with torch_npu.npu.stream(s):
    y = torch.mm(x, x.t()) * mask

torch_npu.npu.synchronize()

# Capture（启用 auto_dispatch_capture 以支持图更新）
with torch_npu.npu.graph(g, stream=s, auto_dispatch_capture=True):
    y = torch.mm(x, x.t()) * mask

# 首次 Replay：使用原始参数
g.replay()

# Update：替换第 2 个算子（mul）的参数
# cpu_update_input 为列表，长度须与 capture 阶段录制的算子数一致
# 每个元素为 dict，key 为算子的 kwarg 名称，value 为新参数
new_mask = torch.zeros(4, 4, device="npu")
cpu_update_input = [
    {},                          # 第 1 个算子（mm）：不更新
    {"other": new_mask},         # 第 2 个算子（mul）：更新 mask
]
g.update(cpu_update_input)

# 再次 Replay：使用更新后的参数
g.replay()
```

关键约束：(1) capture 时须设置 `auto_dispatch_capture=True`，否则 `update()` 将抛出 `RuntimeError`；(2) `cpu_update_input` 列表长度须与 capture 阶段录制的算子数一致，若长度为 1 则自动广播至所有算子；(3) update 在独立的 `update_stream` 上执行，通过 `ExternalEvent` 保证与 capture 流的同步。

---

## 第 4 章 多流捕获机制（Multi-Stream Capture）

### 4.1 概述

ACLGraph 支持在 capture 期间使用多条流（stream）并行执行算子，从而将模型中可并行的计算分支录制到同一张图中。主流（capture stream）承载 capture 生命周期——`capture_begin` 和 `capture_end` 均在主流上调用；副流（secondary stream）在 capture 区间内通过事件（event）与主流建立同步依赖，共同参与同一张图的录制。

这一机制的核心约束源自 ACL RI 的图捕获语义：`capture_begin` 要求当前流为非默认流（`NPUGraph.cpp` L188 中有显式断言），而副流通过 `wait_stream` / `record_event` 与主流同步后，其上提交的算子将被 ACL RI 录制到与主流相同的图中。多流捕获的典型应用场景包括 MoE（Mixture of Experts）架构中的共享专家（shared expert）并行、多分支前馈网络（FFN）并行等——这些场景下，不同分支的计算可在不同流上并发执行，从而在 capture 阶段即建立并行拓扑，replay 时硬件可据此进行流水线调度。

副流上的随机数生成器（RNG）状态需要特殊处理。`NPUGeneratorImpl` 中的 `secondary_stream_capture_state_` 标志用于追踪副流是否已完成首次 capture 期间的事件同步（`NPUGeneratorImpl.h` L135）。`capture_begin` 时该标志被复位为 `false`（`NPUGraph.cpp` L198），在 dropout 等含 RNG 的算子首次在副流上执行时，算子内部会录制 event 同步并将该标志置为 `true`，避免后续同类算子重复录制冗余的同步事件。这一设计确保了多流 capture 下 RNG 序列的确定性与重放正确性。

### 4.2 多流 Capture 时序

下图展示了多流 capture 的 fork-join 模式：主流启动 capture，副流通过 `wait_stream` 加入 capture 上下文，两流各自执行算子后，主流通过 `wait_stream` 等待副流完成，最终在主流上结束 capture。

```mermaid
sequenceDiagram
    participant User
    participant Main as 主流（capture stream）
    participant Side as 副流（secondary stream）
    participant Event as NPUEvent
    participant ACL_RI as ACL RI

    User->>Main: capture_begin()
    Main->>ACL_RI: AclmdlRICaptureBegin(main_stream, mode)
    ACL_RI-->>Main: capture started

    Note over Main: 主流执行算子 A

    User->>Side: side.wait_stream(main)
    Main->>Event: record_event() → e1
    Side->>Event: wait_event(e1)
    Note over Side: 副流获得主流已完成工作的依赖，加入 capture

    par 主流与副流并行执行
        Main->>Main: 执行算子 B（如 FFN matmul）
    and
        Side->>Side: 执行算子 C（如 shared expert matmul）
    end

    User->>Main: main.wait_stream(side)
    Side->>Event: record_event() → e2
    Main->>Event: wait_event(e2)
    Note over Main: 主流等待副流完成，汇合（join）

    Note over Main: 主流执行算子 D（如 add 合并结果）

    User->>Main: capture_end()
    Main->>ACL_RI: AclmdlRICaptureEnd(main_stream)
    ACL_RI-->>Main: model_ri（包含主流 + 副流全部算子）
```

**图 4-1: 多流 capture 的 fork-join 时序**

时序说明：`wait_stream` 的底层实现为 `self.wait_event(stream.record_event())`（`streams.py` L54），即在源流上录制一个事件，目标流等待该事件。在 capture 语境下，这些事件操作被 ACL RI 录制到图中，replay 时按相同的依赖关系执行。fork 点（副流 `wait_stream(main)`）建立副流对主流的依赖；join 点（主流 `wait_stream(side)`）建立主流对副流的依赖。两个同步点之间，主流与副流上的算子形成可并行执行的 DAG 结构。

### 4.3 核心类关系

```mermaid
classDiagram
    class NPUGraph {
        <<C++ / c10_npu>>
        #NPUStream capture_stream_
        #aclmdlRI model_ri_
        #MempoolId_t mempool_id_
        #ska::flat_hash_map captured_generator_states_
        +capture_begin(pool, mode, report_shape)
        +capture_end()
        +replay()
        +register_generator_state(state)
    }

    class NPUStream {
        <<C++ / c10_npu>>
        -c10::Stream stream_
        +wait_stream(stream)
        +wait_event(event)
        +record_event(event) Event
        +operator aclrtStream()
    }

    class NPUEvent {
        <<C++ / c10_npu>>
        -aclrtEvent event_
        -bool is_created_
        -c10::DeviceIndex device_index_
        +record(stream)
        +block(stream)
        +query() bool
    }

    class NPUGeneratorImpl {
        <<C++ / at_npu>>
        -c10::intrusive_ptr~NPUGeneratorState~ state_
        +philox_npu_state(increment) PhiloxNpuState
        +set_secondary_stream_capture_state(bool)
        +register_graph(graph)
    }

    class NPUGeneratorState {
        <<C++ / at_npu>>
        +bool secondary_stream_capture_state_
        +bool capturing_
        +uint32_t offset_intragraph_
        +at::Tensor seed_extragraph_
        +at::Tensor offset_extragraph_
        +capture_prologue()
        +capture_epilogue() uint64_t
        +replay_prologue(wholegraph_increment)
    }

    class PhiloxNpuState {
        <<C++ / at_npu>>
        +bool captured_
        +bool secondary_stream_capture_state_
        +uint32_t offset_intragraph_
    }

    NPUGraph --> NPUStream : capture_stream_
    NPUGraph --> NPUGeneratorState : captured_generator_states_
    NPUStream --> NPUEvent : record_event / wait_event
    NPUGeneratorImpl --> NPUGeneratorState : state_
    NPUGeneratorImpl --> PhiloxNpuState : philox_npu_state() 返回
    NPUGeneratorImpl --> NPUGraph : register_graph()
```

**图 4-2: 多流捕获相关类关系**

类关系说明：`NPUGraph` 通过 `capture_stream_` 持有主流引用。副流不由 `NPUGraph` 直接管理，而是由用户代码创建并通过 `wait_stream` / `record_event` 与主流建立依赖。`NPUEvent` 作为流间同步的基本原语，在 `record` 时绑定到源流，在 `block` 时使目标流等待。`NPUGeneratorImpl` 通过 `state_` 持有 `NPUGeneratorState`，其中 `secondary_stream_capture_state_` 标志用于控制副流上 RNG 相关算子的事件录制行为——首次在副流执行 dropout 类算子时录制同步事件并置 `true`，后续同类算子跳过重复录制。

### 4.4 核心接口

| 接口 | 所在层 | 作用 |
|---|---|---|
| `NPUStream.wait_stream(stream)` | Python | 在当前流上等待目标流已提交的工作完成；底层调用 `self.wait_event(stream.record_event())`，capture 期间该事件操作被录制到图中 |
| `NPUStream.record_event(event)` | Python | 在当前流上录制一个事件，返回 `Event` 对象；capture 期间事件被录制到图的依赖拓扑中 |
| `NPUStream.wait_event(event)` | Python | 使当前流等待指定事件完成后再执行后续工作 |
| `NPUEvent.record(stream)` | C++ | 在指定流上录制事件（`aclrtRecordEvent`） |
| `NPUEvent.block(stream)` | C++ | 使指定流等待此事件（`aclrtStreamWaitEvent`） |
| `NPUGraph.capture_begin(pool, mode, report_shape)` | C++ | 在当前流上启动图录制；断言流非默认流，复位 `secondary_stream_capture_state_` 为 `false` |
| `NPUGraph.capture_end()` | C++ | 在主流上结束图录制；断言结束流与开始流一致 |
| `NPUGeneratorImpl.set_secondary_stream_capture_state(bool)` | C++ | 设置副流 capture 状态标志，控制 RNG 算子是否需要录制额外的流间同步事件 |

### 4.5 使用示例

以下示例展示主流 + 副流的 capture 用法，模拟 MoE 架构中主流执行 FFN、副流执行 shared expert 的并行模式。

```python
import torch
import torch_npu

device = torch.device("npu:0")
torch.npu.set_device(device)

# 准备静态输入
x = torch.randn(32, 64, dtype=torch.float16, device=device)
w_ffn = torch.randn(64, 64, dtype=torch.float16, device=device)
w_shared = torch.randn(64, 64, dtype=torch.float16, device=device)

# 创建主流与副流
capture_stream = torch.npu.Stream()
side_stream = torch.npu.Stream()

# Warmup：确保惰性初始化完成
capture_stream.wait_stream(torch.npu.current_stream())
with torch.npu.stream(capture_stream):
    for _ in range(3):
        side_stream.wait_stream(capture_stream)
        with torch.npu.stream(side_stream):
            _b = torch.matmul(x, w_shared)
        _a = torch.matmul(x, w_ffn)
        capture_stream.wait_stream(side_stream)
        _ = _a + _b
torch.npu.current_stream().wait_stream(capture_stream)
torch.npu.synchronize()

# Capture：在主流上录制，副流通过事件同步加入
g = torch.npu.NPUGraph()
with torch.npu.stream(capture_stream):
    with torch.npu.graph(g, stream=capture_stream):
        # Fork：副流等待主流
        side_stream.wait_stream(capture_stream)

        # 副流执行 shared expert
        with torch.npu.stream(side_stream):
            shared_out = torch.matmul(x, w_shared)

        # 主流执行 FFN
        ffn_out = torch.matmul(x, w_ffn)

        # Join：主流等待副流
        capture_stream.wait_stream(side_stream)

        # 合并结果
        output = ffn_out + shared_out

torch.npu.synchronize()

# Replay
g.replay()
torch.npu.synchronize()

# 更新输入并重放
x.copy_(torch.randn(32, 64, dtype=torch.float16, device=device))
g.replay()
torch.npu.synchronize()
```

关键约束：(1) `capture_begin` 要求主流为非默认流，否则将触发断言失败；(2) 副流必须在 capture 区间内通过 `wait_stream` 与主流建立依赖后，其上的算子才会被录制到同一张图中；(3) capture 结束前，主流须通过 `wait_stream` 等待副流完成（join），确保图的依赖拓扑完整；(4) 副流上使用 RNG 算子（如 dropout）时，框架会自动通过 `secondary_stream_capture_state_` 管理同步事件的录制，用户无需手动干预。

---

## 第 5 章 私有内存池与内存快照

### 5.1 概述

ACLGraph 的 capture-replay 语义要求录制期间分配的内存地址在每次 replay 时保持不变。若 capture 期间的分配与 eager 模式下的常规分配共享同一内存池，replay 时地址可能已被其他张量占用，导致数据错乱。NPUCachingAllocator 通过 **PrivatePool（私有内存池）** 机制解决该问题：capture 期间的所有设备内存分配被隔离到图专属的私有池中，replay 时这些地址被直接复用，不经过常规的 malloc/free 路径。

该机制的工作原理可概括为三个阶段。**隔离阶段**：`capture_begin` 调用 `beginAllocateToPool`，将 `(mempool_id, filter)` 二元组压入 `captures_underway` 向量；此后分配路径中的 `get_pool` 函数检测到 `captures_underway` 非空，通过 `filter` 判断当前流是否处于 capture 状态，若是则将分配路由到 `graph_pools[mempool_id]` 对应的 `PrivatePool` 的 `small_blocks` 或 `large_blocks`，而非全局默认池。**锁定阶段**：`capture_end` 调用 `endAllocateToPool`，将对应条目从 `captures_underway` 中移除，分配路径恢复默认行为；此时 PrivatePool 中的 Block 结构保持 capture 结束时的状态，replay 时这些地址被原样使用。**回收阶段**：`reset` 调用 `releasePool`，递减 PrivatePool 的 `use_count`；当 `use_count` 降为 0 时，该池被加入 `graph_pools_freeable`，后续 `free_cached_blocks` 操作可将其物理内存归还操作系统。

多张图可通过 `graph_pool_handle()` 返回的共享 `MempoolId_t` 共享同一 PrivatePool。在 `beginAllocateToPool` 中，若 `mempool_id` 已存在于 `graph_pools` 中，则递增其 `use_count`；否则创建新的 PrivatePool 实例。这一设计使得 `make_graphed_callables` 中链式录制的前向图与反向图、以及 Graph Tree 中同一分支的多个子图，可以共享内存池以降低峰值内存占用。

### 5.2 私有内存池生命周期时序

```mermaid
sequenceDiagram
    participant User
    participant NPUGraph as NPUGraph(C++)
    participant Allocator as DeviceCachingAllocator
    participant Pool as PrivatePool
    participant ACL_RI as ACL RI

    Note over User, ACL_RI: 阶段 1：capture_begin — 建立隔离

    User->>NPUGraph: capture_begin(pool, mode)
    NPUGraph->>Allocator: beginAllocateToPool(mempool_id, filter)
    Allocator->>Allocator: graph_pools[mempool_id] = new PrivatePool（或 use_count++）
    Allocator->>Allocator: captures_underway.push_back({mempool_id, filter})
    NPUGraph->>ACL_RI: AclmdlRICaptureBegin(stream, mode)

    Note over User, ACL_RI: 阶段 2：算子录制 — 分配路由到 PrivatePool

    User->>Allocator: malloc(size, stream)
    Allocator->>Allocator: get_pool(size, stream)
    Allocator->>Allocator: captures_underway 非空 → 遍历 filter(stream)
    Allocator->>Pool: 匹配成功 → 返回 PrivatePool.small_blocks 或 large_blocks
    Pool-->>Allocator: Block（地址 A）
    Allocator-->>User: 张量使用地址 A

    Note over User, ACL_RI: 阶段 3：capture_end — 解除路由

    User->>NPUGraph: capture_end()
    NPUGraph->>ACL_RI: AclmdlRICaptureEnd(stream)
    NPUGraph->>Allocator: endAllocateToPool(mempool_id)
    Allocator->>Allocator: captures_underway.erase(mempool_id)

    Note over User, ACL_RI: 阶段 4：replay — 地址复用

    User->>NPUGraph: replay()
    NPUGraph->>ACL_RI: AclmdlRIExecuteAsync(model_ri_, stream)
    Note over Pool: PrivatePool 中的地址 A 被 kernel 直接使用，无新分配

    Note over User, ACL_RI: 阶段 5：reset — 回收 PrivatePool

    User->>NPUGraph: reset()
    NPUGraph->>Allocator: releasePool(mempool_id)
    Allocator->>Pool: use_count--
    alt use_count == 0
        Allocator->>Allocator: graph_pools_freeable.insert(mempool_id)
        Note over Allocator: 后续 free_cached_blocks 可 npuFree 该池的物理内存
    end
```

**图 5-1: 私有内存池完整生命周期时序**

时序说明：`beginAllocateToPool` 在图录制开始前即被调用（早于 `AclmdlRICaptureBegin`），确保 capture 期间首个算子的内存分配即被路由到 PrivatePool。`filter` 是一个 lambda，通过 `AclmdlRICaptureGetInfo` 查询当前流的 capture 状态与 `model_ri_` 是否匹配当前图（`NPUGraph.cpp` L222-228），从而在多图并发 capture 场景下正确区分不同图的分配请求。`releasePool` 并不立即释放物理内存，而是将池标记为 freeable；只有当 `use_count` 和 `npuMalloc_count` 均为 0 时，`free_cached_blocks` 才会执行 `npuFree` 归还物理内存。这一延迟释放策略保护了用户可能仍持有的输出张量引用。

### 5.3 核心类结构

```mermaid
classDiagram
    class DeviceCachingAllocator {
        -std::recursive_mutex mutex
        -BlockPool large_blocks
        -BlockPool small_blocks
        -ska::flat_hash_set~Block*~ active_blocks
        -std::vector~pair~ captures_underway
        -ska::flat_hash_map~MempoolId_t, unique_ptr PrivatePool~ graph_pools
        -ska::flat_hash_map~MempoolId_t, PrivatePool*~ graph_pools_freeable
        +malloc(device, size, stream) Block*
        +free(block)
        +beginAllocateToPool(mempool_id, filter)
        +endAllocateToPool(mempool_id)
        +releasePool(mempool_id)
        +getCheckpointState(id) unique_ptr~PrivatePoolState~
        +setCheckpointPoolState(pps) RestoreResult
        -get_pool(size, stream) BlockPool&
        -get_private_pool_head_blocks(pool) vector~Block*~
    }

    class PrivatePool {
        +int use_count
        +int npuMalloc_count
        +BlockPool large_blocks
        +BlockPool small_blocks
    }

    class BlockPool {
        +set~Block*~ blocks
        +set~Block*~ unmapped
        +bool is_small
        +PrivatePool* owner_PrivatePool
    }

    class PrivatePoolState {
        <<extends AllocatorState>>
        +MempoolId_t owner_id
        +vector~SegmentState~ segments
    }

    class SegmentState {
        +vector~BlockState~ blocks
        +bool is_small
    }

    class BlockState {
        +DeviceIndex device
        +aclrtStream stream
        +size_t size
        +void* ptr
        +bool allocated
    }

    class RestoreResult {
        +vector~void*~ allocations_freed
        +vector~Block*~ allocations_created
    }

    DeviceCachingAllocator "1" *-- "*" PrivatePool : graph_pools
    PrivatePool *-- "2" BlockPool : large_blocks / small_blocks
    BlockPool o-- "*" Block : blocks (set)
    DeviceCachingAllocator ..> PrivatePoolState : getCheckpointState() 返回
    DeviceCachingAllocator ..> RestoreResult : setCheckpointPoolState() 返回
    PrivatePoolState *-- "*" SegmentState : segments
    SegmentState *-- "*" BlockState : blocks
```

**图 5-2: 私有内存池与内存快照核心类结构**

类结构说明：`DeviceCachingAllocator` 是单设备维度的分配器实例，持有全局的 `large_blocks` / `small_blocks` 以及图专属的 `graph_pools` 映射。每个 `PrivatePool` 拥有独立的 `large_blocks` 和 `small_blocks`（均为 `BlockPool` 类型），其 `owner_PrivatePool` 指针指回所属的 `PrivatePool`，使得 `get_stat_types_for_pool` 等函数能够区分私有池与全局池。`captures_underway` 向量存储当前正在进行 capture 的 `(MempoolId_t, filter)` 对，`get_pool` 在分配热路径中遍历该向量以决定路由目标——该向量通常为空，因此在非 capture 路径下不引入额外开销（通过 `C10_UNLIKELY` 分支预测优化）。

`PrivatePoolState` 继承自 `AllocatorState`，是内存快照的核心数据结构。它持有 `owner_id`（标识所属池）和 `segments`（该池中所有内存段的状态快照）。每个 `SegmentState` 对应一次 `npuMalloc` 分配的连续内存段，由多个 `BlockState` 组成，记录每个 Block 的地址（`ptr`）、大小（`size`）、是否已分配（`allocated`）等属性。`RestoreResult` 记录恢复过程中被释放和被创建的分配，供上层（Graph Tree 运行时）据此调整张量的 `DataPtr`。

### 5.4 内存快照机制

内存快照（Checkpoint）机制为 Graph Tree 运行时提供了在不同执行分支间切换时恢复分配器状态的能力。该机制包含两个核心操作：**捕获快照**（`getCheckpointState`）和**恢复快照**（`setCheckpointPoolState`）。

**`getCheckpointState(pool_id)`** 在 capture 完成后被调用，捕获指定 PrivatePool 当前所有 Block 的状态。实现上，该函数首先通过 `get_private_pool_head_blocks` 收集池中所有段的头 Block（即 `prev == nullptr` 的 Block），然后构造 `PrivatePoolState` 对象，逐段遍历 Block 链表，为每个 Block 创建 `BlockState` 快照。快照记录的是 capture 结束时的分配器视图——哪些 Block 已分配（对应图的输出张量等活跃张量）、哪些 Block 空闲（可被后续 capture 复用）。该函数要求调用时所有 Block 的 `event_count` 为 0（即无未完成的跨流事件），否则将触发断言失败。

**`setCheckpointPoolState(pps)`** 在 Graph Tree 需要从某个已 replay 的分支切换到另一个分支（或开始新的 capture）时被调用。其执行过程分为三步：

1. **释放当前所有分配**：调用 `freeBlocksAllocatedToPool`，遍历池中所有已分配的 Block 执行 `free`，将它们归还到池的 BlockPool 中。此步骤会记录被释放的指针到 `RestoreResult.allocations_freed`。
2. **重建检查点中的段结构**：遍历快照中的每个 `SegmentState`，通过指针地址在池的 `small_blocks` / `large_blocks` 中定位对应的 Block，调用 `setSegmentStateToCheckpoint` 按快照中的分割方式重新切分 Block 并标记分配状态。
3. **释放检查点中未分配的 Block**：对于快照中标记为未分配的 Block 执行 `free`，恢复其空闲状态。已分配的 Block 指针被记录到 `RestoreResult.allocations_created`。

该机制在 Graph Tree 运行时中发挥关键作用（详见第 6 章）：当执行路径从已 replay 的分支 B 切换到需要新 capture 的分支 D 时，Graph Tree 首先调用 `setCheckpointPoolState` 将分配器恢复到分支 B 起始时的快照状态，再启动新的 capture。这保证了新 capture 期间的分配不会覆盖分支 B 中仍然存活的张量，同时正确释放了上一次 replay 中已失效的临时张量所占用的地址。

### 5.5 核心接口

| 接口 | 所在层 | 作用 |
|---|---|---|
| `beginAllocateToPool(mempool_id, filter)` | C++ / DeviceCachingAllocator | 将 `(mempool_id, filter)` 压入 `captures_underway`；若 `mempool_id` 不存在则创建新 PrivatePool，否则递增 `use_count` |
| `endAllocateToPool(mempool_id)` | C++ / DeviceCachingAllocator | 从 `captures_underway` 中移除对应条目，恢复分配路径的默认行为 |
| `releasePool(mempool_id)` | C++ / DeviceCachingAllocator | 递减 PrivatePool 的 `use_count`；降为 0 时将池加入 `graph_pools_freeable` |
| `get_pool(size, stream)` | C++ / DeviceCachingAllocator（私有） | 分配热路径中的路由函数：`captures_underway` 非空时遍历 filter 匹配，命中则返回 PrivatePool 的 BlockPool，否则返回全局 BlockPool |
| `getCheckpointState(pool_id)` | C++ / DeviceCachingAllocator | 捕获指定 PrivatePool 的完整状态快照，返回 `PrivatePoolState` |
| `setCheckpointPoolState(pps)` | C++ / DeviceCachingAllocator | 将 PrivatePool 恢复到指定快照状态：释放当前分配、重建段结构、返回 `RestoreResult` |
| `graph_pool_handle()` | Python / graphs.py | 返回用户可见的 `MempoolId_t`，用于多图间共享同一 PrivatePool |
| `NPUGraph.pool()` | Python / graphs.py | 返回当前图的 `mempool_id_`，等价于该图对应 PrivatePool 的标识符 |

### 5.6 使用示例：多图共享内存池

以下示例展示两张图通过 `graph_pool_handle()` 共享同一 PrivatePool，实现内存复用与峰值内存降低。

```python
import torch
import torch_npu

device = torch.device("npu:0")

# 两张图共享同一内存池
pool_id = torch_npu.npu.graph_pool_handle()

# 准备静态输入
x1 = torch.randn(64, 128, device=device)
x2 = torch.randn(64, 128, device=device)

g1 = torch_npu.npu.NPUGraph()
g2 = torch_npu.npu.NPUGraph()
s = torch_npu.npu.Stream()

# Warmup
with torch_npu.npu.stream(s):
    y1 = x1 @ x1.t()
    y2 = x2 + x2

torch_npu.npu.synchronize()

# Capture g1，指定共享池
with torch_npu.npu.graph(g1, pool=pool_id, stream=s):
    y1 = x1 @ x1.t()

# Capture g2，使用同一共享池
# g2 的分配可复用 g1 capture 后已释放的临时 Block
with torch_npu.npu.graph(g2, pool=pool_id, stream=s):
    y2 = x2 + x2

# Replay：两张图的 PrivatePool 为同一实例
# 注意：共享池的图不应并发 replay，否则可能发生地址冲突
g1.replay()
torch_npu.npu.synchronize()

g2.replay()
torch_npu.npu.synchronize()

# 清理：两张图的 reset 分别递减 use_count
# 当 use_count 降为 0 时，PrivatePool 的物理内存可被回收
g1.reset()
g2.reset()
```

关键约束：(1) 共享同一内存池的多张图不得并发 replay，因为它们的 kernel 可能写入相同的内存地址；(2) `graph_pool_handle()` 返回的标识符通过 `pool` 参数传入 `capture_begin` 或 `graph` 上下文管理器；(3) 共享池的典型使用场景为 `make_graphed_callables` 中的链式前向/反向图，以及 Graph Tree 中同一执行分支上的多个子图。

---

## 第 6 章 ACLGraph Tree 运行时

### 6.0 概览：控制流如何长成一棵子图树

在 `torch.compile(mode="reduce-overhead")` 模式下，被编译的函数往往不是一张静态图，而是因控制流（`if/else`、变长 decode 等）和输入 invariants（shape、dtype、地址稳定性）的差异被拆为多个子图。`NPUGraphTreeManager` 的职责是在运行时把每次函数调用 **落到已有子图节点上重放**，若不匹配则 **作为新分支录制**，由此逐步生长出一棵以 `NPUGraphNode` 为节点、以"调用顺序"为边、以 `(function_id, invariants)` 为分叉依据的子图树。

![Graph Tree 控制流分支与核心流程](diagrams/graph_tree_control_flow.png)

**图 6-0: Graph Tree 控制流分支示意与 `_run()` 核心流程**

图解要点：

1. **两种分支来源并存**（中上部"运行时生长出的 Graph Tree"）：
   - **控制流不同** → 不同 `function_id`：`A → B`（decode 分支）与 `A → C`（prefill 分支）落在不同 slot（`A.children[fn_id=B]` / `A.children[fn_id=C]`）。
   - **相同 `function_id` 但 invariants 不同** → 同一 slot 内长出多个兄弟：同为 fn_id=B 的 `B1(seq=128)` 与 `B2(seq=256)`；`seq_len` 变化使录制时固化的地址失效，`check_invariants` 失败，于是 B2 作为 B1 的兄弟被追加。

2. **核心分发 `NPUGraphTreeManager._run(inputs, fn_id)`**（左下）：遍历 `current_node.children[fn_id]`（根路径时遍历 `self.roots[fn_id]`），对每个候选调用 `check_invariants()`；命中则 `execute_node()` 进入 `EXECUTION`，全部失败则先 `apply_checkpoint_execution_state_in_allocator()` 把分配器 CPU 侧簿记恢复到父节点录制完成时的快照，再 `record_function()` 进入 `RECORDING` 并把新节点挂到当前路径。

3. **`path_state` 四态由 `_run` 驱动**（右下）：初始态 `NONE` 按三条触发条件分别进入 `WARMUP` / `RECORDING` / `EXECUTION`；`EXECUTION` 下若同一 `fn_id` 的 invariants 变化，可就地转到 `RECORDING`（图中橙色水平迁移）；任一非 `NONE` 状态下当 `all_outputs_are_dead()` 或跨 `torch.compile` 代际，则整条路径回到 `NONE`（下方虚线文字说明）。

后续小节按状态机（6.1）→ 子图间内存池共享（6.2）→ 输入输出处理（6.3）→ 内存快照作用（6.4）展开细节。

### 6.1 执行状态机

Graph Tree 运行时通过 `ExecutionState` 枚举管理每个执行路径的生命周期。`NPUGraphTreeManager` 在其 `path_state` 字段中维护当前路径的状态，并在 `current_node` 属性的 setter 中强制执行"节点为空即状态归零"的不变量——当 `current_node` 被置为 `None` 时，`path_state` 自动重置为 `NONE`。

`ExecutionState` 定义于 `_graph_tree.py` L1850，包含四个状态值：

| 状态 | 语义 |
|---|---|
| `NONE` | 无活跃节点，私有内存池中不存在需要追踪的活跃分配 |
| `WARMUP` | 当前函数正在预热执行，在私有内存池中运行但不录制图 |
| `RECORDING` | 当前函数正在录制 NPU 图，分配器状态将被快照保存 |
| `EXECUTION` | 当前函数正在重放已录制的 NPU 图 |

状态转换关系如下图所示：

```mermaid
stateDiagram-v2
    [*] --> NONE

    NONE --> WARMUP : 首次调用未预热的函数<br/>run_eager()
    NONE --> RECORDING : 已预热函数无匹配子节点<br/>record_function()
    NONE --> EXECUTION : 匹配到已有子节点<br/>execute_node()

    WARMUP --> NONE : can_start_new_generation()<br/>或 all_outputs_are_dead()
    WARMUP --> WARMUP : 后续函数也需预热<br/>run_eager()

    RECORDING --> NONE : can_start_new_generation()<br/>或 all_outputs_are_dead()
    RECORDING --> RECORDING : 后续函数继续录制<br/>record_function()

    EXECUTION --> NONE : can_start_new_generation()<br/>或 all_outputs_are_dead()
    EXECUTION --> EXECUTION : 匹配到子节点<br/>execute_node()
    EXECUTION --> RECORDING : 无匹配子节点，需新录制<br/>apply_checkpoint + record_function()
    EXECUTION --> WARMUP : 后续函数需预热<br/>apply_checkpoint + run_eager()
```

**图 6-1: ExecutionState 状态转换图**

状态转换的核心逻辑位于 `NPUGraphTreeManager._run()` 方法（L2061）。该方法是所有函数调用的入口，其执行流程如下：

1. **尝试结束当前录制或预热**：若 `path_state` 为 `RECORDING`，调用 `try_end_curr_recording()` 检查当前录制路径上的所有输出是否已死亡或代际（generation）已切换；若为 `WARMUP`，调用 `try_end_curr_warmup()` 执行类似检查。两者成功时均将 `current_node` 置为 `None`，触发 `path_state` 归零。

2. **检查是否需要 eager 执行**：若当前函数尚未预热（`function_id` 不在 `warmed_up_functions` 中）或当前路径仍处于 `WARMUP` 状态，则调用 `run_eager()`。若此时 `path_state` 为 `EXECUTION`，需先调用 `apply_checkpoint_execution_state_in_allocator()` 恢复分配器的 CPU 侧簿记状态，因为 replay 不会更新 CPU 侧状态。

3. **尝试匹配已有子节点**：在 `EXECUTION` 或 `NONE` 状态下，遍历 `current_node.children[function_id]`（若 `current_node` 为 `None` 则遍历 `roots`），对每个候选子节点调用 `check_invariants()` 验证输入张量的地址稳定性与内存活跃模式是否匹配。匹配成功则调用 `execute_node()` 进入 `EXECUTION` 状态。

4. **无匹配则新录制**：若所有候选子节点均不匹配，调用 `try_end_curr_execution()` 尝试结束当前执行（若所有输出已死亡）。若 `current_node` 仍非 `None`，调用 `apply_checkpoint_execution_state_in_allocator()` 恢复快照，然后调用 `record_function()` 进入 `RECORDING` 状态。

核心函数说明：

| 函数 | 位置 | 作用 |
|---|---|---|
| `run(new_inputs, function_id)` | L1995 | 公共入口，设置 `mode` 并调用 `_run()`，执行后更新 `running_forwards_with_pending_backwards` 标志 |
| `_run(new_inputs, function_id)` | L2061 | 核心调度逻辑，按上述流程决定执行路径 |
| `execute_node(node, new_inputs)` | L2230 | 设置 `current_node` 与 `path_state = EXECUTION`，调用 `node.run()` 重放图 |
| `run_eager(new_inputs, function_id)` | L2239 | 创建 `NPUWarmupNode` 并执行，设置 `path_state = WARMUP` |
| `record_function(new_inputs, function_id)` | L2202 | 创建 `NPUGraphNode` 并录制，设置 `path_state = RECORDING` |
| `try_end_curr_recording(function_id)` | L2350 | 检查录制路径输出是否全部死亡或代际已切换，成功则重置状态 |
| `try_end_curr_execution()` | L2373 | 检查执行路径输出是否全部死亡或代际已切换，成功则重置状态 |
| `try_end_curr_warmup(function_id)` | L2392 | 检查预热路径输出是否全部死亡或代际已切换，成功则重置状态 |

代际（generation）机制在状态转换中发挥关键作用。`can_start_new_generation()` 通过比较 `current_gen` 与 `GenerationTracker.generation`（或 `MarkStepBox.mark_step_counter`）判断是否进入了新的 `torch.compile` 调用。进入新代际意味着上一轮编译的输出不再需要保护，当前路径可被安全终止。该机制配合 `running_forwards_with_pending_backwards` 标志，确保在前向已执行但反向尚未执行的场景下不会过早释放前向输出。

### 6.2 子图间内存池共享

同一 `TreeManagerContainer` 下的所有函数共享同一 `mempool_id`（即同一 PrivatePool）。这一设计使得链式子图之间无需复制中间张量——前一子图的输出地址对后一子图直接可见，后一子图可以复用前一子图中已死亡张量释放的内存块。然而，共享内存池也引入了核心挑战：replay 仅执行 device 侧操作，不更新 CPU 侧的分配器簿记（bookkeeping）。当执行路径需要从 replay 切换到新的 capture 或 warmup 时，分配器的 CPU 侧状态与 device 侧的实际内存布局之间将出现不一致。内存快照的 checkpoint 机制正是为解决这一问题而设计的。

`TreeManagerContainer`（L181）是每个设备上的单例容器，持有 `NPUGraphTreeManager` 的强引用以及引用计数相关的簿记。当所有使用该容器的 `npugraphify_fn` 均已死亡且所有输出张量也已死亡时，容器将 `tree_manager` 置为 `None` 并释放关联的 `NPUGraph` 对象，从而触发 PrivatePool 的 `use_count` 递减。

`NPUGraphTreeManager.__init__()`（L1893）在初始化时创建一个 `NPUGraph` 实例并对其执行一次空 capture，以激活并持有共享内存池：

```python
self.graph = torch.npu.NPUGraph()
self.npu_graphs_thread_pool = torch.npu.graph_pool_handle()
with torch.npu.graph(self.graph, pool=self.npu_graphs_thread_pool, stream=self.stream, ...):
    pass
```

此后，所有通过该 `TreeManager` 录制的子图均使用 `self.npu_graphs_thread_pool` 作为 `pool` 参数，确保分配路由到同一 PrivatePool。

以下时序图展示从已录制子图 A 的执行切换到新子图 B 的录制过程中，内存池状态的保存与恢复流程：

```mermaid
sequenceDiagram
    participant TM as NPUGraphTreeManager
    participant NodeA as NPUGraphNode A
    participant Alloc as DeviceCachingAllocator
    participant NodeB as NPUGraphNode B

    Note over TM: path_state = EXECUTION<br/>current_node = A

    TM->>NodeA: execute_node(A, inputs)
    NodeA->>NodeA: graph.replay()
    Note over Alloc: CPU 侧簿记未更新<br/>device 侧已按 A 的录制模式执行

    Note over TM: 新函数 B 到达，无匹配子节点<br/>需要录制新子图

    TM->>TM: try_end_curr_execution()
    Note over TM: current_node 仍非 None<br/>（A 的输出仍有存活引用）

    TM->>TM: apply_checkpoint_execution_state_in_allocator()
    TM->>NodeA: remove_path_cached_tensors()
    TM->>NodeA: data_ptrs_dead_since_invocation()
    NodeA-->>TM: ptrs_to_deallocate

    TM->>Alloc: _npu_setCheckpointPoolState(<br/>device, A.checkpointed_caching_state,<br/>stale_storages=[], live_storages)
    Note over Alloc: 恢复 CPU 侧簿记到 A 录制完成时的快照<br/>Block 分割与分配标记回到快照状态

    TM->>Alloc: _npu_npuCachingAllocator_raw_delete(ptr)<br/>对每个已死亡张量的 data_ptr
    Note over Alloc: 释放自 A 执行以来已死亡的张量内存<br/>这些 Block 变为空闲，可被 B 的录制复用

    TM->>NodeB: record_function(inputs, function_id_B)
    NodeB->>NodeB: NPUGraphNode.__init__()
    Note over NodeB: 在共享内存池中录制<br/>新分配使用上一步释放的空闲 Block
    NodeB->>NodeB: _record(model, inputs)
    NodeB->>NodeB: _add_first_outputs(outputs)
    NodeB->>Alloc: _npu_getCheckpointState(device, pool)
    Note over NodeB: 保存 B 录制完成后的快照<br/>到 B.checkpointed_caching_state

    Note over TM: path_state = RECORDING<br/>current_node = B
```

**图 6-2: 子图间内存池共享与快照恢复时序**

`apply_checkpoint_execution_state_in_allocator()` 方法（L2510）是上述流程的核心。其执行步骤为：

1. 调用 `current_node.remove_path_cached_tensors()` 清除路径上所有节点的缓存张量输出，避免这些缓存持有的引用阻止内存回收。
2. 收集路径上所有仍然存活的 storage 弱引用（`path_live_weakrefs()`）。
3. 调用 `current_node.data_ptrs_dead_since_invocation()` 识别自上次执行以来已死亡的张量的 `data_ptr`。
4. 调用 `_npu_setCheckpointPoolState()` 将分配器恢复到 `checkpointed_caching_state` 快照，同时传入当前存活的 storage 引用列表，确保恢复后这些存活的 Block 不被错误释放。
5. 对已死亡张量的 `data_ptr` 逐一调用 `_npu_npuCachingAllocator_raw_delete()` 执行释放，使这些内存块可被后续录制复用。

该机制保证了以下不变量：在新录制开始时，分配器的 CPU 侧簿记准确反映 device 侧的内存布局——已分配的 Block 对应仍然存活的张量，空闲的 Block 对应已死亡或从未分配的区域。

### 6.3 输入输出处理

`NPUGraphNode`（L743）是 Graph Tree 中单次图录制的核心抽象。每个节点将输入张量按地址稳定性分为三类，并在录制时登记输出的 storage 别名关系，以便在后续 replay 中高效重建用户可见的输出张量。

#### 输入分类

NPU 图录制要求输入张量的地址在多次 replay 之间保持一致：录制时的 `copy_` 目标地址被固化到图中，replay 时 kernel 直接读取该地址。`NPUGraphNode` 在构造函数中将输入分为三类：

```mermaid
classDiagram
    class NPUGraphNode {
        +static_input_idxs: List~int~
        +non_static_input_idx: List~int~
        +npugraph_managed_idxs: List~int~
        +static_input_data_ptrs: List~Optional int~
        +reconstructed_inputs: List~InputType~
        +expanded_dims: List~List int~
        +_copy_inputs_and_remove_from_src()
        +check_static_inputs_are_stable()
        +_allocate_and_copy_recording_inputs()
        +run_first_inputs()
        +run()
    }

    class StaticInput {
        <<category>>
        地址跨调用不变
        模型权重 / 优化器状态 / 常量
        录制时直接引用原始地址
    }

    class ManagedInput {
        <<category>>
        由 Graph Tree 管理
        前一子图的输出张量
        地址由共享内存池保证稳定
    }

    class NonStaticInput {
        <<category>>
        地址每次调用可能变化
        用户数据 / 激活值
        每次 replay 需 copy 到录制地址
    }

    NPUGraphNode --> StaticInput : static_input_idxs
    NPUGraphNode --> ManagedInput : npugraph_managed_idxs ⊂ static_input_idxs
    NPUGraphNode --> NonStaticInput : non_static_input_idx
```

**图 6-3: NPUGraphNode 输入分类**

三类输入的定义与处理方式如下：

| 类别 | 索引字段 | 判定条件 | 录制时处理 | Replay 时处理 |
|---|---|---|---|---|
| Static Input | `static_input_idxs`（L841） | 由 `WrappedFunction.static_input_idxs` 指定，加上 managed input 索引 | 直接引用原始张量地址 | 通过 `check_static_inputs_are_stable()` 验证地址未变 |
| Managed Input | `npugraph_managed_idxs`（L821） | `_is_npu_graph_recorded_tensor(t)` 返回 `True`，即张量的 storage 地址存在于当前路径的 `path_weakrefs` 中 | 作为 static input 的子集处理 | `check_invariants()` 验证 managed 指针稳定 |
| Non-static Input | `non_static_input_idx`（L845） | 不属于 `static_input_idxs` 的所有输入 | `_allocate_and_copy_recording_inputs()` 在共享内存池中分配新 storage，将数据 copy 过去 | `_copy_inputs_and_remove_from_src()` 将新数据 copy 到录制时分配的地址 |

`_copy_inputs_and_remove_from_src()`（L998）是 replay 热路径上的关键操作：它仅对 `non_static_input_idx` 中的张量执行批量 `torch._foreach_copy_`，并将源张量引用置为 `None` 以尽早释放用户侧内存。对于存在 `expanded_dims` 的张量（由 `get_expanded_dims` 在构造时预计算），copy 前先通过 `index_expanded_dims` 选取非展开维度，避免对展开维度执行无效写入。

#### 输出处理

录制完成后，`NPUGraphNode` 不直接保存输出张量（这会阻止其内存在后续录制中被复用），而是保存重建输出所需的元数据（`outputs_metadata`）和 storage 别名信息（`output_storage_alias`）。

`_add_first_outputs()`（L1268）在首次录制时对每个输出张量进行分类：

| 输出类型 | `output_storage_alias` 值 | 说明 |
|---|---|---|
| 非张量（`int` / `None`） | `UnaliasedStorage` | 直接保存原始值 |
| 别名静态输入的张量 | `None` | 保存到 `static_output_tensors`，不参与 storage 生命周期追踪 |
| 别名前序图输出的张量 | `AliasesPriorGraphOutput(depth, index)` | 记录其别名目标在路径中的 (depth, output_index) |
| 别名当前图其他输出的张量 | `AliasesNewOutput(index)` | 记录其别名目标在当前输出列表中的索引 |
| 全新 storage 的张量 | `UnaliasedStorage` | 标记 `unaliased_in_all_paths[i] = True`，后续可缓存 |

该函数还在分类完成后调用 `_npu_getCheckpointState()` 保存分配器快照到 `checkpointed_caching_state`，并记录录制后所有存活输出的 `(depth, output_index)` 到 `live_indices_after_graph`。

`reconstruct_outputs()`（L1089）在每次 replay 后重建用户可见的输出张量。其逻辑按优先级依次处理：

1. **缓存张量命中**：对于 `unaliased_in_all_paths` 为 `True` 且已初始化的输出，直接返回缓存的 `TensorImpl`（`cached_tensor_outputs[i]`），避免每次 replay 重新构造张量对象。仅需重置 `_backward_hooks` 以适配 `aot_autograd` 的行为。
2. **静态输出**：对于别名静态输入的张量（`static_output_tensors[i]` 非 `None`），直接返回保存的张量引用。
3. **需重建的张量**：根据 `output_storage_alias` 中的别名信息，通过 `prepare_alias_info_for_tensor_construction()` 获取正确的 `UntypedStorage`（对于 `AliasesPriorGraphOutput`，从 `path_weakrefs` 中解引用；对于 `AliasesNewOutput`，使用已构建的输出张量的 storage），然后调用 `_reconstruct_from_tensor_metadata()` 构造新张量。

`all_outputs_are_dead()`（L1193）通过遍历 `live_indices_after_graph` 中记录的所有 `(depth, output_index)`，检查对应的 `path_weakrefs` 是否仍然存活。当所有引用均已失效时返回 `True`，此时 `try_end_curr_execution()` 或 `try_end_curr_recording()` 可安全终止当前路径，将 `path_state` 重置为 `NONE`。

### 6.4 内存快照的作用

第 5 章介绍了 `getCheckpointState` / `setCheckpointPoolState` 的分配器层实现。本节将该机制置于 Graph Tree 的实际运行场景中，说明快照在多子图生命周期管理中的具体作用。

Graph Tree 运行时的核心约束为：共享同一内存池的多个子图，其录制和执行必须互不覆盖彼此仍然存活的张量。快照机制是满足这一约束的关键手段——它在每次录制完成时捕获分配器状态，在需要切换执行路径时恢复该状态，并配合死亡张量识别机制释放不再需要的内存。

以下时序图展示一个典型场景：function A 完成录制并执行，随后 function B 需要录制，期间涉及快照保存、状态恢复与内存回收的完整流程。

```mermaid
sequenceDiagram
    participant TM as NPUGraphTreeManager
    participant A as NPUGraphNode A
    participant B as NPUGraphNode B
    participant Alloc as DeviceCachingAllocator
    participant Pool as PrivatePool

    Note over TM: === 阶段 1: A 录制 ===

    TM->>A: record_function()
    A->>A: _record(model, inputs)
    Note over A, Pool: 在共享池中录制，分配器记录所有分配

    A->>A: _add_first_outputs(outputs)
    Note over A: 登记输出 storage 别名关系<br/>记录 live_indices_after_graph

    A->>Alloc: _npu_getCheckpointState(device, pool)
    Alloc-->>A: checkpointed_caching_state
    Note over A: 快照保存了录制完成时的 Block 布局：<br/>· 哪些 Block 已分配（A 的输出张量）<br/>· 哪些 Block 空闲（可被后续录制复用）

    Note over TM: path_state = RECORDING

    Note over TM: === 阶段 2: A 执行 ===

    TM->>A: execute_node(A, new_inputs)
    A->>A: _copy_inputs_and_remove_from_src()
    A->>A: graph.replay()
    Note over Alloc: replay 仅执行 device 侧 kernel<br/>CPU 侧簿记保持 replay 前的状态<br/>（与录制完成时的快照一致）

    A->>A: reconstruct_outputs()
    Note over TM: path_state = EXECUTION<br/>current_node = A

    Note over TM: === 某些 A 的输出张量被用户释放 ===
    Note over A: outputs_weakrefs 中部分引用失效<br/>但仍有存活的输出

    Note over TM: === 阶段 3: B 需要录制 ===

    TM->>TM: _run(inputs_B, function_id_B)
    Note over TM: 无匹配子节点<br/>需要新录制

    TM->>TM: try_end_curr_execution()
    Note over TM: A 仍有存活输出<br/>current_node 保持不变

    TM->>TM: apply_checkpoint_execution_state_in_allocator()

    TM->>A: remove_path_cached_tensors()
    Note over A: 清除缓存的 TensorImpl<br/>允许 storage 引用计数降至 0

    TM->>A: data_ptrs_dead_since_invocation()
    Note over A: 对比 recorded_liveness_after_graph<br/>与当前 _get_liveness() 的差异<br/>识别自 A 执行以来已死亡的输出
    A-->>TM: ptrs_to_deallocate = [ptr1, ptr2, ...]

    TM->>Alloc: _npu_setCheckpointPoolState(<br/>device, A.checkpointed_caching_state,<br/>stale=[], live_storages)
    Note over Alloc: 1. freeBlocksAllocatedToPool：释放所有已分配 Block<br/>2. setSegmentStateToCheckpoint：按快照重建 Block 分割<br/>3. 重新标记快照中已分配的 Block

    TM->>Alloc: _npu_npuCachingAllocator_raw_delete(ptr1)
    TM->>Alloc: _npu_npuCachingAllocator_raw_delete(ptr2)
    Note over Pool: 已死亡张量的 Block 被释放为空闲<br/>仍存活张量的 Block 保持已分配状态

    Note over TM: === 阶段 4: B 录制 ===

    TM->>B: record_function(inputs_B, function_id_B)
    B->>B: _record(model, inputs)
    Note over B, Pool: B 的新分配可复用阶段 3 中释放的空闲 Block<br/>A 仍存活的输出张量不会被覆盖

    B->>B: _add_first_outputs(outputs)
    B->>Alloc: _npu_getCheckpointState(device, pool)
    Alloc-->>B: B.checkpointed_caching_state
    Note over B: B 保存自己的快照<br/>供后续路径切换使用

    Note over TM: path_state = RECORDING<br/>current_node = B
```

**图 6-4: 内存快照在 Graph Tree 子图切换中的完整流程**

上述流程中涉及的三个核心函数及其协作关系如下：

**`checkpointed_caching_state`**（L950）是 `NPUGraphNode` 的实例属性，保存该节点录制完成时的分配器快照（`AllocatorState` 对象）。在 `_add_first_outputs()` 的末尾（L1356），通过 `_npu_getCheckpointState(device, pool)` 获取并赋值。该快照是录制完成瞬间的分配器视图：每个 Block 的地址、大小、是否已分配均被记录。后续任何需要基于该节点执行后状态进行新录制的场景，都依赖此快照恢复。

**`data_ptrs_dead_since_invocation()`**（L1577）比较该节点录制完成后的输出活跃状态（`recorded_liveness_after_graph`）与当前实际活跃状态（通过 `_get_liveness(path_weakrefs)` 实时计算）的差异。`_get_different_indices()` 逐元素比较两个二维布尔矩阵，找出从"存活"变为"死亡"的 `(depth, output_index)` 对。然后从对应节点的 `outputs_metadata` 中提取 `data_ptr`，返回需要释放的地址列表。这些地址对应的 Block 在快照恢复后仍被标记为"已分配"，必须通过 `_npu_npuCachingAllocator_raw_delete` 显式释放，否则将导致内存泄漏。

**`_check_liveness()`**（L1480）是一个静态辅助方法，用于验证给定的 `(depth, output_index)` 列表中的所有引用是否均已死亡。它在 `check_invariants()` 中被调用以检查 `expected_dead_indices_before_graph`——即父节点录制完成后到当前节点录制开始前，预期应该死亡的张量引用。若检查失败（某些本应死亡的张量仍然存活），说明当前的内存活跃模式与录制时不一致，该子节点不能被复用，需要寻找其他匹配子节点或创建新录制。

三者的协作保证了以下不变量：在 Graph Tree 的任意路径切换点，分配器的 CPU 侧簿记准确反映 device 侧的物理内存状态——已分配的 Block 严格对应仍然存活的张量 storage，空闲的 Block 严格对应已死亡或从未使用的内存区域。这一不变量是共享内存池安全性的基石。

---

## 第 7 章 Pin Memory 支持

### 7.1 概述

第 5 章讨论了 device memory 的 PrivatePool 机制——capture 期间的设备内存分配被路由到图专属池，replay 时地址被直接复用。Host 侧的 pinned memory（通过 `pin_memory()` 分配）面临相同的地址稳定性需求，但存在一个关键差异：**已使用的 host block 在 graph 存活期间不可复用**，只能"故意泄漏"（intentional leak）。

这一差异的根本原因在于 device memory 与 host memory 在 graph capture 语义下的不对称性。Device memory 的所有读写操作（kernel 执行、`memcpy`）均被录入 graph，replay 时按序重放可完整重建内存状态；因此同一私有池内的 block 在不同 kernel 间复用是安全的。而 host memory 的写入（如 `fill_`、`copy_`）是 CPU 指令，不在 graph 录制范围内。Graph 中引用 host memory 的操作仅限于 H2D `memcpy`（`aclrtMemcpyAsync`），该指令在 replay 时直接读取 host 地址处的当前物理内容。若某个 host block 在 capture 期间被使用后又被回收并复用，replay 时 `memcpy` 将读到错误的数据。

基于上述约束，torch_npu 通过 `CachingHostAllocator` 的私有池机制实现 host memory 的地址隔离，具体策略如下：

1. **分配隔离**：capture 期间的 `pin_memory()` 分配被路由到与 `mempool_id` 绑定的 `HostPrivatePool`，与默认池互不干扰。
2. **故意泄漏**：`free()` 路径检测 `was_allocated_during_stream_capture_` 标记；若 block 曾被任何 stream 使用过（`event_count_ > 0`），则跳过回收——该 block 既不进入 free list，也不记录 event，直至 graph 被 `reset` 且 `release_pool` 将 `use_count` 降为 0 后，在下一次 `host_empty_cache()` 中统一清理。
3. **未使用 block 可回收**：若 capture 期间分配的 block 从未被任何 stream 使用（`event_count_ == 0`），则 `process_events` 仍可将其归还 free list，避免无谓的内存浪费。

该机制的实现完全依赖上游 PyTorch 的 `CachingHostAllocatorImpl` 模板基类（`ATen/core/CachingHostAllocator.h`），torch_npu 侧仅需实现两个后端虚方法并在 `NPUGraph` 的生命周期钩子中注册 host allocator。

### 7.2 Host 私有池生命周期时序

```mermaid
sequenceDiagram
    participant User
    participant NPUGraph as NPUGraph(C++)
    participant HostAlloc as CachingHostAllocator
    participant HostPool as HostPrivatePool
    participant DevAlloc as DeviceCachingAllocator

    Note over User, DevAlloc: 阶段 1：capture_begin — 注册 host 私有池

    User->>NPUGraph: capture_begin(pool, mode)
    NPUGraph->>DevAlloc: beginAllocateToPool(mempool_id, filter)
    NPUGraph->>HostAlloc: begin_allocate_to_pool(mempool_id, filter)
    HostAlloc->>HostAlloc: create_or_incref_pool_under_lock(mempool_id)
    HostAlloc->>HostAlloc: captures_underway_.push_back({mempool_id, filter})
    HostAlloc->>HostAlloc: captures_underway_empty_ = false

    Note over User, DevAlloc: 阶段 2：算子录制 — pin_memory() 路由到 HostPrivatePool

    User->>User: tensor.pin_memory()
    User->>HostAlloc: allocate(size)
    HostAlloc->>HostAlloc: captures_underway_empty_? → false → 遍历 filter
    HostAlloc->>HostPool: filter 匹配 → 分配到 HostPrivatePool.free_list
    HostPool-->>HostAlloc: Block（地址 H，was_allocated_during_stream_capture_ = true）
    HostAlloc-->>User: pinned tensor（地址 H）
    Note over User: H2D memcpy 将地址 H 录入 graph 的 memcpy 指令

    Note over User, DevAlloc: 阶段 3：capture_end — 解除路由

    User->>NPUGraph: capture_end()
    NPUGraph->>DevAlloc: endAllocateToPool(mempool_id)
    NPUGraph->>HostAlloc: end_allocate_to_pool(mempool_id)
    HostAlloc->>HostAlloc: captures_underway_.erase(mempool_id)

    Note over User, DevAlloc: 阶段 4：replay — 地址 H 被 memcpy 指令直接引用

    User->>NPUGraph: replay()
    Note over HostPool: 地址 H 的物理内容被 graph 中的 aclrtMemcpyAsync 读取

    Note over User, DevAlloc: 阶段 5：reset — 释放 host 私有池

    User->>NPUGraph: reset()
    NPUGraph->>DevAlloc: releasePool(mempool_id)
    NPUGraph->>HostAlloc: release_pool(mempool_id)
    HostAlloc->>HostPool: use_count--
    alt use_count == 0
        HostAlloc->>HostAlloc: graph_pools_freeable_.insert(mempool_id)
        Note over HostAlloc: 下次 host_empty_cache() 时统一释放泄漏的 block
    end
```

**图 7-1: Host 私有池完整生命周期时序**

时序说明：host allocator 的注册时机紧随 device allocator 之后（`NPUGraph.cpp` L237-241）。`filter` lambda 通过 `AclmdlRICaptureGetInfo` 查询流的 capture 状态与 `model_ri_` 是否匹配当前图，在嵌套 capture 或多图共享 pool 场景下实现精确路由。`captures_underway_empty_` 是一个 `atomic<bool>`，非 capture 路径（占绝大多数）通过 relaxed load 快速跳过 filter 遍历，避免引入 `shared_mutex` 开销。`release_pool` 仅递减 `use_count`，实际内存释放延迟到 `host_empty_cache()`，确保用户仍持有的输出张量引用不会悬空。

### 7.3 核心类结构

```mermaid
classDiagram
    class CachingHostAllocatorImpl~S,E,B~ {
        <<CRTP 模板基类>>
        #BlockPool default_pool_
        #ska::flat_hash_map graph_pools_
        #ska::flat_hash_map graph_pools_freeable_
        #vector captures_underway_
        #atomic~bool~ captures_underway_empty_
        #shared_mutex instance_mutex_
        +allocate(size) pair~void*,void*~
        +free(ctx)
        +begin_allocate_to_pool(pool_id, filter)
        +end_allocate_to_pool(pool_id)
        +release_pool(pool_id)
        #get_allocation_pool_for_current_stream()*
        #get_current_stream()* S
        #stream_is_capturing(s)* bool
    }

    class NPUCachingHostAllocatorImpl {
        -ska::flat_hash_set npu_ptrs_
        -mutex npu_ptrs_mutex_
        +get_current_stream() NPUStream
        +stream_is_capturing(s) bool
        +ptr_check(ptr) bool
        #allocate_host_memory(size, ptr)
        #free_block(block)
    }

    class NPUCachingHostAllocator {
        <<实现 CachingHostAllocatorInterface>>
        -unique_ptr~NPUCachingHostAllocatorImpl~ impl_
        -once_flag init_config
        +allocate(size) DataPtr
        +free(ctx)
        +begin_allocate_to_pool(pool_id, filter)
        +end_allocate_to_pool(pool_id)
        +release_pool(pool_id)
        +empty_cache()
        -setAllocator()
    }

    class HostBlock~S~ {
        +size_t size_
        +void* ptr_
        +bool allocated_
        +size_t event_count_
        +flat_hash_set~S~ streams_
        +MempoolId_t owning_pool_
        +bool was_allocated_during_stream_capture_
    }

    class HostPrivatePool {
        +MempoolId_t id
        +int use_count
        +BlockPool blocks
    }

    CachingHostAllocatorImpl <|-- NPUCachingHostAllocatorImpl : CRTP 继承
    NPUCachingHostAllocator o-- NPUCachingHostAllocatorImpl : impl_
    CachingHostAllocatorImpl *-- HostPrivatePool : graph_pools_
    HostPrivatePool *-- HostBlock : blocks (free_list)
```

**图 7-2: Host CachingAllocator 类层次与私有池结构**

类结构说明：`CachingHostAllocatorImpl` 是 PyTorch 上游提供的 CRTP 模板基类，包含完整的私有池管理逻辑（`begin_allocate_to_pool` / `end_allocate_to_pool` / `release_pool`）以及分配路由、free 路径的"故意泄漏"策略。`NPUCachingHostAllocatorImpl` 继承该模板并实现两个关键虚方法：`get_current_stream()` 返回当前 NPU 流，`stream_is_capturing()` 通过 `AclmdlRICaptureGetInfo` 查询流的 capture 状态。`NPUCachingHostAllocator` 是面向外部的 allocator 接口层，持有 `impl_` 指针并通过 `setAllocator()`（`std::call_once`）延迟初始化——每个池管理接口入口处均调用 `setAllocator()` 以确保 `impl_` 已绑定。

### 7.4 核心接口

| 接口 | 所在类 | 调用时机 | 说明 |
|------|--------|----------|------|
| `get_current_stream()` | `NPUCachingHostAllocatorImpl` | 分配路由时 | 返回 `c10_npu::getCurrentNPUStream()`，若设备未初始化则先调用 `SetCurrentDevice()` |
| `stream_is_capturing(s)` | `NPUCachingHostAllocatorImpl` | 分配路由时 | 通过 `AclmdlRICaptureGetInfo` 查询流 `s` 是否处于 capture 状态 |
| `begin_allocate_to_pool(id, filter)` | `CachingHostAllocatorImpl` | `capture_begin` | 创建/递增私有池，将 `(id, filter)` 加入 `captures_underway_` |
| `end_allocate_to_pool(id)` | `CachingHostAllocatorImpl` | `capture_end` | 从 `captures_underway_` 移除对应条目 |
| `release_pool(id)` | `CachingHostAllocatorImpl` | `reset` / `~NPUGraph` | 递减 `use_count`；归零时加入 `graph_pools_freeable_` |
| `host_empty_cache()` | `NPUCachingHostAllocator` | capture 前 / 手动调用 | 清理 `graph_pools_freeable_` 中的已泄漏 block，释放物理内存 |

### 7.5 Device Memory 与 Host Memory 的复用差异

理解"故意泄漏"策略的关键在于 device memory 与 host memory 在 graph 语义下的本质差异。

Device memory 的所有读写操作——kernel 执行和 `memcpy`——均被 graph 录制。Replay 时 graph 按序重放全部操作，每次 replay 都会重建 block 的完整状态。因此，即使同一地址在 capture 期间先后被不同张量使用，replay 时后序 kernel 的写入会覆盖前序状态，数据始终正确。Device allocator 甚至实现了 `free_safe_blocks_in_capture()` 机制，通过 DAG 拓扑分析在 capture 期间安全复用 block。

Host memory 的写入（如 `fill_`、`copy_`）是 CPU 指令，不在 graph 录制范围内。Graph 中引用 host address 的仅有 H2D `memcpy` 指令，它在 replay 时读取的是 host 地址处的**当前物理内容**——即 capture 结束时的终值。若两个 H2D `memcpy` 引用同一 host 地址，但 capture 期间该地址先后被写入不同数据，replay 时两条 `memcpy` 都将读到最后一次写入的值，导致第一条 `memcpy` 拷贝错误数据。

| 维度 | Device Memory | Host Memory |
|------|---------------|-------------|
| 写入方式 | kernel / `memcpy`（在 graph 中） | CPU 指令（不在 graph 中） |
| Replay 时状态重建 | 按序重放 kernel 重建状态 | 无重建机制，保留 capture 终值 |
| 能否安全复用同一地址 | 可以，replay 重新写入正确值 | 不可以，复用导致先前数据被覆盖 |
| 复用决策依据 | DAG 拓扑分析 | 无法判断，只能放弃复用 |

因此，host memory 的"内容"本身不在 graph 的控制范围内。要保证 replay 正确性，capture 期间每次 `pin_memory()` 分配的地址必须唯一且在 graph 存活期间永不回收，这正是"故意泄漏"策略的本质原因。

### 7.6 使用示例

以下示例展示在 ACLGraph capture 区间内安全使用 `pin_memory()` 的典型模式：

```python
import torch
import torch_npu

device = "npu:0"
torch.npu.set_device(device)

# 准备输入（静态形状）
x = torch.randn(32, 64, dtype=torch.float16, device=device)

# Warmup：在非默认流上执行一次，预热分配器
s = torch.npu.Stream()
with torch.npu.stream(s):
    # pin_memory() 产生 host 侧 pinned tensor
    host_buf = x.cpu().pin_memory(device=device)
    y = host_buf.to(device, non_blocking=True)
torch.npu.synchronize()

# Capture
g = torch.npu.NPUGraph()
with torch.npu.stream(s):
    with torch.npu.graph(g, stream=s):
        # capture 期间的 pin_memory() 分配被路由到 HostPrivatePool
        host_buf = x.cpu().pin_memory(device=device)
        # H2D memcpy 被录入 graph，引用 host_buf 的固定地址
        y = host_buf.to(device, non_blocking=True)
torch.npu.synchronize()

# Replay：host_buf 的地址与 capture 时一致
x.copy_(torch.randn(32, 64, dtype=torch.float16, device=device))
g.replay()
torch.npu.synchronize()

# 清理：graph 析构后泄漏的 host block 在 empty_cache 时释放
del g
torch_npu.npu.host_empty_cache()
```

关键约束：(1) `pin_memory()` 返回的 host tensor 的 `data_ptr()` 在 graph 存活期间保持不变，多次 replay 均引用同一地址；(2) graph 析构（`reset`）后，泄漏的 host block 被标记为 freeable，需调用 `host_empty_cache()` 才会实际释放物理内存；(3) 当前实现要求 `pin_memory_expandable_segments` 配置为 `False`（默认值），否则 `capture_begin` 将抛出异常，因为 `NPUExpandableHostAllocatorImpl` 未集成私有池逻辑。

---

## 第 8 章 Inductor Graph Partition 切图机制

**注：本章描述的是 PyTorch 上游 Inductor 编译后端的实现（源码位于 `torch/_inductor/`），而非 torch_npu 的特有逻辑。ACLGraph/CUDAGraph 作为 reduce-overhead 模式的执行后端，直接受切图结果驱动。**

### 8.1 概述

`torch.compile(mode="reduce-overhead")` 启用后，Inductor 编译后端将生成的 kernel 图交由 CUDAGraph（或 ACLGraph）后端进行 capture-replay，以消除 host 侧逐算子调度开销。然而，并非所有算子都能被录入 CUDAGraph：CPU/Meta 设备算子、包含动态形状的算子、存在 input mutation 的算子、不安全的自定义算子等均无法参与 capture。若将这些算子强行纳入 CUDAGraph 录制，将导致 capture 失败或运行时错误。

为解决此问题，Inductor 的 `Scheduler` 在代码生成（codegen）阶段通过 `should_partition` 方法逐节点判定切图条件，将完整的调度节点序列分割为多个连续子图（partition）。每个 partition 被标记为 cudagraphable 或 non-cudagraphable：前者独立生成 wrapper 函数并在 post-compile 阶段进行 cudagraphify；后者直接内联到主 `call` 函数中以 eager 方式执行。这一机制确保了 CUDAGraph 的 capture 范围仅包含安全算子，同时最大化可录制子图的覆盖面。

切图流程的关键入口为 `Scheduler.codegen` 方法（`scheduler.py:6589`）。当 `config.graph_partition` 为 `True` 时，调用 `_codegen_partitions`；否则退化为对全部节点的统一 codegen。在 `_codegen_partitions` 中，先调用 `graph_partition` 完成节点分割与签名计算，再对每个 partition 分别生成代码。post-compile 阶段，`cudagraph_partition_post_compile`（`output_code.py:271`）为每个 cudagraphable partition 独立执行 cudagraphify。

### 8.2 切图流程时序

图 8-1 展示了从 Scheduler 代码生成到各 partition 独立 cudagraphify 的完整时序。

```mermaid
sequenceDiagram
    autonumber
    participant S as Scheduler
    participant SP as should_partition
    participant GP as graph_partition
    participant CG as _codegen_partition_wrapper
    participant W as WrapperCodegen
    participant PC as cudagraph_partition_post_compile

    S->>S: codegen() 判断 config.graph_partition
    S->>GP: _codegen_partitions() → graph_partition()

    loop 遍历 self.nodes
        GP->>SP: should_partition(node)
        SP-->>GP: 返回切图理由 (str) 或 None
        GP->>GP: 相邻同类节点归入同一 partition<br/>类型切换时插入 partition 边界
    end

    GP->>GP: get_graph_partition_signature()<br/>计算每个 partition 的输入/输出签名
    GP->>GP: compute_graph_partition_maps()<br/>建立 partition ↔ 全图的索引映射
    GP-->>S: 返回 (partitions, signatures)

    loop 遍历 (partition, signature) 对
        alt signature.skip_cudagraph == True
            S->>S: _codegen(partition) — 内联到主 call 函数
        else cudagraphable partition
            S->>CG: _codegen_partition_wrapper(partition, signature)
            CG->>W: 生成独立 partition_N wrapper 函数
            CG->>W: codegen_partition_call() — 在主函数中插入调用
        end
    end

    Note over S,PC: === post-compile 阶段 ===
    PC->>PC: 遍历 compiled_graph.partition_maps
    loop 每个 cudagraphable partition
        PC->>PC: get_partition_cudagraph_metadata()
        PC->>PC: cudagraphify(partition_fn, metadata)
    end
    PC->>PC: recursively_apply_fns(cudagraphify_fns)<br/>将 cudagraphify 后的函数替换原始 partition 函数
```

**图 8-1: Inductor Graph Partition 切图与 cudagraphify 时序**

### 8.3 核心类结构

图 8-2 展示了切图机制涉及的核心类及其关系。

```mermaid
classDiagram
    class Scheduler {
        +nodes: list~BaseSchedulerNode~
        -_graph_partition_counter: Iterator
        +should_partition(node) Optional~str~
        +graph_partition() tuple
        +codegen() void
        -_codegen_partitions() void
        -_codegen_partition_wrapper(partition, signature) void
        +reorder_for_minimizing_partition(nodes) list
        +compute_graph_partition_maps(signatures) void
        +get_graph_partition_signature(partitions, skip_cudagraphs) list
    }

    class GraphPartitionSignature {
        <<frozen dataclass>>
        +symbol_inputs: OrderedSet~Symbol~
        +input_nodes: dict~str, IRNode|Expr|TorchBindObject~
        +output_nodes: list~IRNode~
        +input_deallocation: dict~str, bool~
        +skip_cudagraph: bool
        +constant_names: list~str~
    }

    class GraphPartitionMap {
        <<frozen dataclass>>
        +id: int
        +input_index_mapping: list~Optional~int~~
        +output_index_mapping: list~Optional~int~~
        +constant_names: list~str~
    }

    class InvokeSubgraph {
        <<ExternKernel>>
        +subgraph: Subgraph
        +operands: Sequence~IRNode~
        +outputs: Sequence~IRNode~
        +create(subgraph, *operands) list
    }

    class CompiledFxGraph {
        +partition_maps: Optional~list~GraphPartitionMap~~
        +recursively_apply_fns: Callable
        +cudagraph_info: CudagraphCachedInfo
    }

    Scheduler --> GraphPartitionSignature : graph_partition() 生成
    Scheduler --> GraphPartitionMap : compute_graph_partition_maps() 生成
    CompiledFxGraph --> GraphPartitionMap : 持有 partition_maps
    GraphPartitionSignature ..> GraphPartitionMap : 映射转换
```

**图 8-2: Graph Partition 核心类结构**

**类职责说明：**

- **`Scheduler`**：Inductor 调度器，负责节点融合、排序与代码生成。切图逻辑的入口在其 `codegen` 方法中，通过 `should_partition` 逐节点判定，`graph_partition` 执行实际分割。
- **`GraphPartitionSignature`**（`ir.py:214`）：描述单个 partition 的接口签名，包括输入节点映射、输出节点列表、符号输入、输入释放标志以及 `skip_cudagraph` 标志。codegen 阶段依据此签名生成 partition wrapper 函数的参数列表与返回值。
- **`GraphPartitionMap`**（`utils.py:213`）：建立 partition 级别的输入/输出索引到全图级别输入/输出索引的映射。post-compile 阶段 `cudagraph_partition_post_compile` 依据此映射为每个 partition 提取正确的 static input indices、mutated input indices 等元数据。
- **`InvokeSubgraph`**（`ir.py:8848`）：表示 `invoke_subgraph` 高阶算子的 IR 节点，用于在图中显式调用子图。与 partition 机制配合，支持子图级别的独立编译与 cudagraphify。
- **`CompiledFxGraph`**（`output_code.py`）：编译后图的容器，持有 `partition_maps` 列表和 `recursively_apply_fns` 回调，在 post-compile 阶段驱动各 partition 的 cudagraphify。

### 8.4 切图判定规则

`should_partition`（`scheduler.py:5949`）对每个 `BaseSchedulerNode` 返回切图理由字符串（表示该节点不可 cudagraph 化）或 `None`（表示可安全录入 CUDAGraph）。下表列出所有判定条件及其优先级顺序：

| 优先级 | 判定条件 | 返回的切图理由 | 源码位置 |
|---|---|---|---|
| 1 | 用户通过 `config.custom_should_partition_ops` 显式指定的 `FallbackKernel` 算子 | `"custom partition op: {op_name}"` | L5958–5967 |
| 2 | CUDAGraph 未启用（`config.triton.cudagraphs == False`）且无自定义 partition wrapper | `"partition includes all ops when cudagraphs is disabled"` | L5972–5976 |
| 3 | `FusedSchedulerNode`：递归检查所有子节点，任一子节点命中则整个融合节点命中 | 子节点的切图理由 | L5978–5983 |
| 4 | 节点不在 GPU 设备上（CPU / Meta 设备算子） | `"{device} ops"` | L5987–5988 |
| 5 | `DeviceCopy` 节点（跨设备拷贝） | `"DeviceCopy ops"` | L5990–5991 |
| 6 | `Conditional` 节点（控制流） | `"Conditional ops"` | L5993–5994 |
| 7 | 存在 unbacked bindings（动态符号绑定） | `"unbacked binding ops"` | L5996–5997 |
| 8 | 不安全的自定义算子（`is_cudagraph_unsafe_op` 返回 `True`，包括 `FORBIDDEN_CUDAGRAPH_OPS`、带 `cudagraph_unsafe` tag 的算子、布尔索引 `index_put_`、控制流节点等） | `"CUDAGraph-unsafe custom ops"` | L5999–6000 |
| 9 | 使用了 cudagraph-unsafe unbacked symint（由 `config.cudagraph_unsafe_unbacked_ops` 指定的算子产出的符号被当前节点引用） | `"uses cudagraph-unsafe unbacked symint: {sym}"` | L6002–6003 |
| 10 | 动态形状算子（启用 `config.triton.cudagraph_skip_dynamic_graphs` 时，节点涉及符号变量） | `"dynamic shape ops"` | L6006–6008 |

### 8.5 核心接口

| 接口 | 位置 | 签名 | 说明 |
|---|---|---|---|
| `Scheduler.should_partition` | `scheduler.py:5949` | `(node: BaseSchedulerNode) → Optional[str]` | 判定单个节点是否需要从 CUDAGraph 中切出，返回切图理由或 `None` |
| `Scheduler.graph_partition` | `scheduler.py:6495` | `() → tuple[list[PartitionType], list[GraphPartitionSignature]]` | 将 `self.nodes` 分割为 partition 列表，同时计算每个 partition 的签名与映射 |
| `Scheduler.compute_graph_partition_maps` | `scheduler.py:6081` | `(signatures: list[GraphPartitionSignature]) → None` | 为每个 cudagraphable partition 构建 `GraphPartitionMap`，写入 `V.graph.partition_maps` |
| `Scheduler._codegen_partitions` | `scheduler.py:6714` | `() → None` | 切图后的代码生成入口：cudagraphable partition 生成独立 wrapper 函数，non-cudagraphable partition 内联到主函数 |
| `Scheduler._codegen_partition_wrapper` | `scheduler.py:6597` | `(partition, signature) → None` | 为单个 cudagraphable partition 生成 `partition_N` wrapper 函数并在主函数中插入调用 |
| `cudagraph_partition_post_compile` | `output_code.py:271` | `(example_inputs, compiled_graph, cudagraphs, constants, boxed_forward_device_index) → None` | post-compile 阶段遍历 `partition_maps`，为每个 partition 独立执行 cudagraphify |
| `Scheduler.reorder_for_minimizing_partition` | `scheduler.py:6370` | `(nodes: list[BaseSchedulerNode]) → list[BaseSchedulerNode]` | 通过 BFS 拓扑排序重排节点，使相同类型（cudagraphable / non-cudagraphable）的节点尽量相邻，从而最小化 partition 数量 |

### 8.6 示例：含 CPU 算子的模型触发切图

以下示例演示当模型中混合了 GPU 算子与 CPU 算子时，Inductor 如何自动将计算图拆分为多个 partition。

```python
import torch

class MixedDeviceModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = torch.nn.Linear(64, 64)

    def forward(self, x):
        # partition 0: cudagraphable — GPU 上的线性变换与 ReLU
        y = torch.relu(self.linear(x))
        # partition 1: non-cudagraphable — 转移到 CPU 执行 item()
        scalar = y.sum().cpu().item()
        # partition 2: cudagraphable — 回到 GPU 继续计算
        z = y * scalar
        return z

model = MixedDeviceModel().cuda()
x = torch.randn(8, 64, device="cuda")

# reduce-overhead 模式启用 CUDAGraph + graph partition
compiled_model = torch.compile(model, mode="reduce-overhead")
output = compiled_model(x)
```

在上述代码中，`y.sum().cpu().item()` 涉及 GPU-to-CPU 的 `DeviceCopy` 以及 CPU 上的 `item()` 操作。`should_partition` 将在 `DeviceCopy` 节点处返回 `"DeviceCopy ops"`、在 CPU 算子处返回 `"cpu ops"`，从而将原始图切分为三个 partition：

| Partition | 类型 | 包含算子 | 处理方式 |
|---|---|---|---|
| 0 | cudagraphable | `linear` → `relu` → `sum` | 生成 `partition_0` wrapper 函数，post-compile 阶段 cudagraphify |
| 1 | non-cudagraphable | `DeviceCopy` → `cpu` → `item` | 内联到主 `call` 函数，eager 执行 |
| 2 | cudagraphable | `mul` | 生成 `partition_1` wrapper 函数，post-compile 阶段 cudagraphify |

可通过设置环境变量 `TORCH_LOGS="+cudagraphs"` 观察切图日志输出，日志将打印每个 partition 的节点数、类型（cudagraphable / non-cudagraphable）以及非 cudagraphable 节点的具体切图理由。
