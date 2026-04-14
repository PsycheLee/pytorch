# PyTorch Inductor Graph Partition 特性分析与 torch_npu 适配评估

> 分析对象：PyTorch 主干 `torch/_inductor/` 下的 `graph_partition` 特性
> 适配目标：`torch_npu/torch_npu/_inductor/` 与 `torch_npu/torch_npu/npu/_graph_tree.py`
> 分析依据：源码（不依赖文档），路径以 `pytorch/torch/_inductor/` 与 `torch_npu/torch_npu/` 为前缀。

---

## 1. Background

### 1.1 要解决的问题

`torch.compile` 走 `Inductor + cudagraph_trees` 时，要求**整张 Inductor 图**全部 cudagraph-safe，否则只能整图 fallback 到 eager。但实际模型几乎总会出现：

- CPU 算子（`.item()`、`nonzero`、size 同步等）
- `cudagraph_unsafe` 标签的算子（如 `aten._fused_moving_avg_obs_fq_helper`、`aten._local_scalar_dense`）
- 控制流（`Conditional`、`WhileLoop`）
- Sparse tensor 输出
- 动态 shape unbacked symint
- `DeviceCopy` 跨设备拷贝

**Graph Partition** 的思路：在 Inductor scheduler 阶段就把一张图按"是否 cudagraph-safe"切成多段子图，每段独立 codegen 成一个 subgraph 函数，再仅对 cudagraph-safe 的段做 `cudagraphify`，cudagraph-unsafe 的段直接 inline 进 `call` 主函数。从而把"整图全有/全无"变成"哪段能加速哪段加速"。

### 1.2 关键 API 与配置映射

| 维度 | CUDA 路径 | NPU 等价物 |
|------|-----------|-----------|
| 配置开关 | `torch._inductor.config.graph_partition` | 同（共用 inductor config） |
| Cudagraph 开关 | `config.triton.cudagraphs` | 同 |
| 重排开关 | `config.triton.reorder_for_reducing_graph_partitions` | 同 |
| 跳过列表 | `config.custom_should_partition_ops` | 同 |
| 图录制句柄 | `torch.cuda.CUDAGraph()` | `torch.npu.NPUGraph()` |
| 流 | `torch.cuda.Stream()` | `torch.npu.Stream()` |
| Cudagraphify 入口 | `torch._inductor.compile_fx.cudagraphify` | torch_npu 已 monkey-patch 为 `npugraphify` |
| Cudagraph trees | `torch._inductor.cudagraph_trees.cudagraphify_impl` | `torch_npu.npu._graph_tree.npugraphify_impl` |
| 不安全 op 集合 | `FORBIDDEN_CUDAGRAPH_OPS`、`Tag.cudagraph_unsafe` | 暂无 NPU 专属扩展 |

### 1.3 为何在项目中存在

`graph_partition` 是 PyTorch 主干于 2024 年下半年合入的特性（默认开启：`os.environ.get("TORCHINDUCTOR_GRAPH_PARTITION", "1")`），它把"图能不能 cudagraph"的决策点从"整图层面"下沉到了"节点层面"，使更多模型能从 cudagraph 受益。对 NPU 这种**eager 算子粒度大、host 派发开销显著**的硬件来说，让尽可能多的子段进入 ACL Graph 录制，比 CUDA 收益更大。

---

## 2. Use Cases

| 场景 | 描述 |
|---|---|
| **混合 device 模型** | 模型中既有 NPU 算子又有少量 CPU 算子（如 `len()`、loss 标量），原本整图无法 cudagraph，partition 之后只把 CPU 段从 cudagraph 区域剥离出去。 |
| **含 fallback 的模型** | 出现 `_local_scalar_dense`、`nonzero`、自定义 fallback kernel 等不可录制算子，partition 把它们 inline 到 `call`，其余 NPU 段全部 ACL Graph 化。 |
| **动态 shape + cudagraph** | 配置 `cudagraph_skip_dynamic_graphs=True` 时，原来整图 fallback；现在只把"含 dynamic shape symbol"的节点切出去。 |
| **控制流子图** | 模型含 `cond/while_loop`，partition 把控制流节点单独成段，其余直跑 cudagraph。 |
| **自定义 partition 点** | 用户通过 `config.custom_should_partition_ops` 指定 op 名做手动切分（如某个 communication 算子）。 |

---

## 3. Overall Flow

### 3.1 Level-1 系统级流程（Inductor 编译阶段）

```mermaid
graph TD
    A[Dynamo 输出 fx GraphModule] --> B[compile_fx → GraphLowering]
    B --> C[Scheduler.__init__ 节点排序与融合]
    C --> D{config.graph_partition?}
    D -->|否| E[Scheduler._codegen 整图 codegen]
    D -->|是| F[Scheduler._codegen_partitions]
    F --> G[graph_partition 切段]
    G --> H[get_graph_partition_signature 收集 IO]
    H --> I[compute_graph_partition_maps 建立映射]
    I --> J[逐段 _codegen_partition_wrapper]
    J --> K[wrapper.codegen_partition_call 生成调用代码]
    K --> L[最终 Runner 串联所有 partition_X 函数]
    L --> M[CompiledFxGraph.post_compile]
    M --> N[cudagraph_partition_post_compile]
    N --> O[recursively_apply_fns: 把每段 wrap 成 cudagraphify 后的 callable]
```

### 3.2 Level-2 切段决策流程

`Scheduler.graph_partition`（`scheduler.py:6495`）通过单次线性扫描完成切段，关键判定是 `should_partition`：

```mermaid
graph TD
    Start[遍历 self.nodes] --> Cur[读取当前 node]
    Cur --> Q1{should_partition node ?}
    Q1 -->|不切| BG[加入 cudagraphable 组]
    Q1 -->|应切| BR[加入 non-cudagraphable 组]
    BG --> Same{当前段类型与上段一致?}
    BR --> Same
    Same -->|是| Append[追加到当前段]
    Same -->|否| Flush[切出新段, push partitions]
    Append --> Next[下一节点]
    Flush --> Next
    Next --> End{遍历完?}
    End -->|否| Cur
    End -->|是| Done[输出 partitions + skip_cudagraphs 列表]
```

`should_partition`（`scheduler.py:5949-6010`）的判定优先级：

| # | 判定 | 触发原因 |
|---|------|---------|
| 1 | `op_name in config.custom_should_partition_ops` | 用户手工指定 |
| 2 | `not config.triton.cudagraphs and not _unstable_customized_partition_wrapper` | 没开 cudagraph，所有 op 进入 unsafe 段（即"不切，全部当 unsafe"） |
| 3 | `FusedSchedulerNode` 递归 | 任一子节点 unsafe 则整体 unsafe |
| 4 | `not node.is_gpu()` | 设备类型不在 `GPU_TYPES` |
| 5 | `isinstance(node.node, ir.DeviceCopy)` | 跨设备拷贝 |
| 6 | `isinstance(node.node, ir.Conditional)` | 控制流 |
| 7 | `node.node.unbacked_bindings` | 含 unbacked symint 绑定 |
| 8 | `is_cudagraph_unsafe_op(node.node)` | 命中 `FORBIDDEN_CUDAGRAPH_OPS` 或 `Tag.cudagraph_unsafe` |
| 9 | `_uses_cudagraph_unsafe_unbacked_symint` | 使用了 `config.cudagraph_unsafe_unbacked_ops` 标记的 unbacked symint |
| 10 | `cudagraph_skip_dynamic_graphs and 节点用到 symbol` | 全局开关下任何 dynamic 节点都切 |

返回 `None` 即"该节点 cudagraph-safe"，否则返回切分原因字符串（用于日志/计数）。

### 3.3 Level-2 重排流程

启用 `reorder_for_reducing_graph_partitions=True` 时（默认 True，`scheduler.py:1565`），在切段前会先执行两轮重排：

```mermaid
graph TD
    A[原始拓扑序 nodes] --> B[maybe_reorder_for_minimizing_partition]
    B --> C[reorder_for_minimizing_partition: BFS 拓扑 优先聚合同色节点]
    C --> D{reorder 后 peak memory < 1.1 * 原 peak?}
    D -->|是| E[采用重排序]
    D -->|否| F[回退原序]
    E --> G[reorder_for_partition_with_simple_dependency]
    F --> G
    G --> H[简单依赖节点: 无 dep 前置 / 仅被 OutputNode 用 后置]
    H --> I[最终用于切段的节点序]
```

第一轮（`reorder_for_minimizing_partition` `scheduler.py:6367`）通过两个堆（cudagraphable / non-cudagraphable）的 BFS 拓扑序，**保证不破坏同色节点的相对顺序**前提下尽量批量处理同色节点，把切段数降到 BFS 视角下的下界。

第二轮（`reorder_for_partition_with_simple_dependency` `scheduler.py:6463`）做轻量级的"前置/后置"再排，把 partition-only 的孤立节点拉到首尾。

### 3.4 Level-2 Codegen 与运行时挂载

```mermaid
sequenceDiagram
    participant Sch as Scheduler
    participant W as PythonWrapperCodegen
    participant Sub as SubgraphPythonWrapperCodegen
    participant Out as CompiledFxGraph
    participant Runner as Runner (运行时)
    Sch->>W: _codegen_partitions(): 进入主 wrapper
    Sch->>Sch: graph_partition(): 切段+签名
    loop 每个 partition
        alt skip_cudagraph
            Sch->>W: _codegen(partition) 直接 inline 到 call
        else cudagraphable
            Sch->>Sub: init_wrapper_code(is_subgraph=True, partition_signatures=...)
            Sch->>Sub: _codegen(partition) 生成子图函数体
            Sch->>W: define_subgraph_launcher_fn(partition_X 代码块)
            Sch->>W: codegen_partition_call(id, signature)
        end
    end
    W->>W: set_all_partition_names(N)
    W->>Out: 生成 Runner 类与 call 入口
    Out->>Out: post_compile → cudagraph_partition_post_compile
    Out->>Runner: recursively_apply_fns([cudagraphify, ...])
```

最终生成的 Python 代码长这样（示意）：

```python
def partition_0(args):  # SubgraphPythonWrapperCodegen 产出
    ...
    return (out0, out1)

def partition_1(args):
    ...
    return (out2,)

class Runner:
    def __init__(self, partitions):
        self.partitions = partitions

    def recursively_apply_fns(self, fns):
        new_callables = []
        for fn, c in zip(fns, self.partitions):
            new_callables.append(fn(c))
        self.partitions = new_callables

    def call(self, args):
        # graph 输入 unpack
        ...
        # cudagraph-unsafe 段直接 inline
        ...
        # cudagraph-safe 段：通过 self.partitions[i] 调用
        partition0_args = [a, b, s0]
        del a, b
        (out0, out1) = self.partitions[0](partition0_args)
        del partition0_args
        ...
        return (out_final,)

runner = Runner(partitions=[partition_0, partition_1])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns
```

`cudagraph_partition_post_compile`（`output_code.py:271`）拿到 `compiled_graph.partition_maps` 后，为每段构造 `cudagraphify_fn = partial(cudagraphify, ...)`，然后 `recursively_apply_fns(cudagraphify_fns)` 一次性把每段子图替换成 cudagraphify 之后的 callable。**这里的 `cudagraphify` 是 `compile_fx` 模块里那个全局函数**——torch_npu 把它 monkey-patch 成了 `npugraphify`，所以这条链路对 NPU 已经透明可达。

---

## 4. Key Data Structures

### 4.1 类图

```mermaid
classDiagram
    class Scheduler {
        +list~BaseSchedulerNode~ nodes
        +Optional~torch.device~ default_device_context
        +graph_partition() tuple
        +should_partition(node) Optional~str~
        +get_graph_partition_signature(parts, skips) list
        +compute_graph_partition_maps(sigs) None
        +reorder_for_minimizing_partition(nodes) list
        +_codegen_partitions() None
        +_codegen_partition_wrapper(p, sig) None
    }
    class GraphPartitionSignature {
        +OrderedSet~Symbol~ symbol_inputs
        +dict~str,IRNode~ input_nodes
        +list~IRNode~ output_nodes
        +dict~str,bool~ input_deallocation
        +bool skip_cudagraph
        +list~str~ constant_names
    }
    class GraphPartitionMap {
        +int id
        +list~Optional~int~~ input_index_mapping
        +list~Optional~int~~ output_index_mapping
        +list~str~ constant_names
    }
    class CompiledFxGraph {
        +Callable current_callable
        +Callable recursively_apply_fns
        +Any compiled_fn_runner
        +list~GraphPartitionMap~ partition_maps
        +CudagraphCachedInfo cudagraph_info
        +post_compile(...)
    }
    class CudagraphMetadata {
        +Sequence placeholders
        +OrderedSet~int~ static_input_idxs
        +OrderedSet~int~ mutated_input_idxs
        +list stack_traces
        +dict constants
    }
    class PythonWrapperCodegen {
        +list~str~ all_partition_names
        +write_launcher_fn_call_get_indent()
        +codegen_partition_call(id, sig)
        +define_subgraph_launcher_fn(name, code)
        +set_all_partition_names(N)
    }
    class SubgraphPythonWrapperCodegen {
        +str subgraph_name
        +PythonWrapperCodegen parent_wrapper
        +Optional~GraphPartitionSignature~ partition_signatures
        +get_graph_inputs() dict
        +get_graph_outputs() list
        +codegen_allocation(buffer)
    }
    class CUDAGraphWrapper {
        +Optional~Callable~ wrapper
    }
    Scheduler --> GraphPartitionSignature : 创建
    Scheduler --> GraphPartitionMap : 创建
    Scheduler --> PythonWrapperCodegen : 驱动 codegen
    PythonWrapperCodegen <|-- SubgraphPythonWrapperCodegen
    SubgraphPythonWrapperCodegen --> GraphPartitionSignature : 使用
    CompiledFxGraph --> GraphPartitionMap : partition_maps
    CompiledFxGraph --> CudagraphMetadata : 经 get_partition_cudagraph_metadata 派生
    CompiledFxGraph ..> CUDAGraphWrapper : _unstable_customized_partition_wrapper
```

### 4.2 关键类型补充说明

| 名称 | 文件:行 | 作用 |
|---|---|---|
| `GraphPartitionSignature` | `ir.py:213` | 一段 partition 的"对外契约"：输入节点（含 IRNode/Expr/TorchBindObject）、输出节点、输入是否可释放、所需符号输入、是否跳过 cudagraph、constants 名单 |
| `GraphPartitionMap` | `utils.py:213` | 把一段 partition 的输入/输出索引映射回**整图**的输入/输出索引（None = 该位置不是图级 IO） |
| `_unstable_customized_partition_wrapper` | `utils.py:4251` | 用户可注入的 partition 包装器钩子，签名 `(fn, CUDAGraphWrapperMetadata) -> fn`；用于完全自定义 partition 的封装方式（绕过 cudagraphify） |
| `CUDAGraphWrapperMetadata` | `utils.py:4218` | 当前 partition 在所有 partition 中的索引（`partition_index/num_partitions`），便于自定义 wrapper 区分首尾段 |
| `CudagraphMetadata` | `cudagraph_utils.py:360` | 单段 partition cudagraphify 所需的元数据：placeholders、静态/可变输入索引、stack traces、constants |
| `Runner`（运行时） | wrapper 生成的代码 | 持有所有 partition callable，提供 `call` 入口与 `recursively_apply_fns`，是连接 codegen 与 runtime cudagraph 化的桥梁 |

---

## 5. Concrete Examples

### 例 1：纯 GPU 整图 → 单段 partition

```python
import torch
import torch._inductor.config as ic
ic.graph_partition = True
ic.triton.cudagraphs = True

@torch.compile
def f(x, y):
    return torch.relu(x @ y) + 1

x = torch.randn(64, 64, device="cuda")
y = torch.randn(64, 64, device="cuda")
print(f(x, y))
# partition 切段结果：1 段，整段 cudagraphable
# 对应 wrapper 仍然生成 Runner.call → self.partitions[0](args)
```

### 例 2：含 CPU op，partition 把 CPU 段剥离

```python
@torch.compile
def f(x):
    z = x.sum()                      # GPU
    n = z.item()                     # CPU 同步，cudagraph-unsafe
    return torch.full((n,), 1.0, device="cuda")

# partition 切成 3 段：
#   p0: x.sum()                    cudagraphable
#   p1: .item() + Python int 转换   inline 进 call (skip_cudagraph=True)
#   p2: torch.full(...)             cudagraphable
# 仅 p0、p2 走 npugraphify（NPU 上）
```

### 例 3：自定义 partition 切点

```python
import torch._inductor.config as ic
ic.graph_partition = True
ic.triton.cudagraphs = True
ic.custom_should_partition_ops = ["aten.scaled_dot_product_attention.default"]

@torch.compile
def f(q, k, v):
    out = torch.nn.functional.scaled_dot_product_attention(q, k, v)
    return out + 1
# scaled_dot_product_attention 被强制划入 unsafe 段，
# 它前后的 op 各自独立成 cudagraphable 段
```

### 例 4：自定义 partition wrapper（替代 cudagraphify）

```python
from torch._inductor.utils import set_customized_partition_wrappers, CUDAGraphWrapperMetadata

def my_wrapper(fn, meta: CUDAGraphWrapperMetadata):
    print(f"wrapping partition {meta.partition_index}/{meta.num_partitions}")
    def wrapped(args):
        # 例如：在这里录制 ACL Graph、做 profiling、做 IPC fence
        return fn(args)
    return wrapped

set_customized_partition_wrappers(my_wrapper)
# 之后再 torch.compile：每段 partition 会被 my_wrapper 包装，而不再走 cudagraphify
```

---

## 6. Pros and Cons

| 维度 | 优势 | 限制/代价 |
|---|---|---|
| **覆盖率** | 把"整图非全 safe → 0 cudagraph"变为"按段加速"，显著扩大可加速模型范围 | 切段过多时 partition 之间的 host 派发与 stream 同步开销可能吃掉 cudagraph 的收益 |
| **运行时延迟** | 同色节点连续聚合后单段更大，cudagraph replay 收益最大化 | 每段独立 cudagraphify ⇒ 多个独立 cudagraph 实例，capture 开销与显存 pool 复杂度上升 |
| **内存** | 输入张量跨 partition 时强制加入下一段输出，让 cudagraph 管理静态地址 | 上述策略会延长 cudagraph-managed tensor 的生命周期，潜在增加 peak memory；BFS 重排还专门做了 1.1× 预算限制 |
| **可调试性** | `cudagraphs_log` 可在 DEBUG 级别打印每段切段原因（含 IR 类型、fx target、stack trace） | partition 后的代码结构复杂，traceback 跨 `Runner.call → self.partitions[i] → cudagraphify → graph.replay` |
| **可扩展性** | 提供 `_unstable_customized_partition_wrapper` 与 `custom_should_partition_ops`，硬件后端可深度定制 | 接口标记 unstable，未来可能变化 |
| **兼容性** | 同时兼容 cudagraph trees / 非-trees / dynamic shape 的多种组合 | 不支持 `cpp_wrapper` 与 `aot_mode`：`maybe_disable_graph_partition`（`compile_fx.py:702`）会强制关掉 |

**关键 caveat**：

1. `graph_partition` 与 `triton.cudagraphs` 是**两个开关**。仅打开 partition 不打开 cudagraphs 时（且未注入自定义 wrapper），`should_partition` 第 ② 条会让所有 op 都进入 "unsafe 段"，等价于不切——这是设计上的"防误用闸门"。
2. `_unstable_customized_partition_wrapper` 与 cudagraphify **互斥**：注入 wrapper 后 `post_compile` 走的是 `recursively_apply_fns(customized_wrappers_with_metadata)` 分支，不会再调用 cudagraphify。
3. `compute_graph_partition_maps` 只为 cudagraphable 段建立 map（`signature.skip_cudagraph` 段直接 `continue`）；运行时 `cudagraph_partition_post_compile` 也只对这些段做 cudagraphify，二者数量必须一致——这是 `[Note: Graph Partition Map for CUDAGraph]` 的强约束。
4. partition 输入若不在段内释放，会被强制额外作为输出返回（`scheduler.py:6287`），目的是把它转成"cudagraph 管理的静态地址"。

---

## 7. DEBUG Methods

### 7.1 打开切段日志

```python
import torch._logging as tl
tl.set_logs(cudagraphs="DEBUG")  # 触发 cudagraphs_log
```
- **作用**：`scheduler._log_graph_partitions` 会打印每段的节点数、IO 数、是否 cudagraphable；对 unsafe 段还会逐节点打印切分原因（`reason=...`、`ir=...`、`fx=...`）以及 stack_trace。
- **使用时机**：模型整图本应 cudagraph 但实际跑出大量 partition / 性能不及预期。
- **看什么**：日志开头的 `Created N graph partitions: M cudagraphable, K non-cudagraphable`，以及 unsafe 段的 reason。

### 7.2 强制整图非 partition 化（对照实验）

```python
import torch._inductor.config as ic
ic.graph_partition = False
```
- **作用**：临时禁用，验证某 bug 是不是 partition 引入的。
- **看什么**：是否有"原本能跑现在挂"或"性能波动"的 case。

### 7.3 观察切段计数

```python
from torch._dynamo.utils import counters
# torch.compile 跑一遍后：
print(counters["inductor"]["cudagraph_partitions"])  # 总 partition 数
print(counters["inductor"]["cudagraph_skips"])
```
- **作用**：定量看 partition 是否如预期。
- **看什么**：partition 数与代码长度、切段原因匹配。

### 7.4 输出生成的 Python 包装代码

```bash
TORCH_COMPILE_DEBUG=1 TORCH_LOGS="output_code" python my_model.py
```
- **作用**：直接看 `Runner.call` 与 `partition_X` 函数定义。
- **看什么**：partition 数、每段的 args/del/return 是否符合预期，是否漏掉了 device guard。

### 7.5 打印切段原因（无日志时手动）

```python
from torch._inductor.scheduler import Scheduler
orig = Scheduler.should_partition
def traced(self, node):
    r = orig(self, node)
    if r:
        print(f"[partition] {node.get_name()} -> {r}")
    return r
Scheduler.should_partition = traced
```
- **作用**：当全局日志设置不便时，临时 monkey-patch 拿到所有切分点。

### 7.6 决策表

| 现象 | 推荐 DEBUG 方法 |
|---|---|
| "应能 cudagraph 实际没有" | 7.1 看 cudagraphs_log → 找 reason |
| 性能比关 partition 还差 | 7.3 + 7.4：partition 数、Runner 调度开销 |
| 怀疑 partition 引发 numeric/crash | 7.2 关掉做 A/B |
| 想知道某具体 op 为什么进 unsafe 段 | 7.1（含 fx target 和 stack trace） |
| 自定义 wrapper 没生效 | 7.4 看 Runner 是否仍调用了 cudagraphify |

---

## 8. torch_npu 适配评估（重点）

下面把所有"torch_npu 跑 graph_partition 需要补的工作"列出来。每条都标注**当前状态 / 原因 / 建议改法**。

### 8.1 已经能复用的部分（无需改动）

| 复用点 | 现状 |
|---|---|
| `is_gpu("npu")` | `torch_npu/_inductor/utils.py:33 patch_is_gpu()` 已把 `'npu'` 加入 `GPU_TYPES`，`should_partition` 第 ④ 条放行。 |
| `cudagraphify` 入口 | `torch_npu/utils/_graph_tree.py:379 _apply_npugraph_tree_methods()` 已 `torch._inductor.compile_fx.cudagraphify = npugraphify`，`cudagraph_partition_post_compile` 内 `from .compile_fx import cudagraphify` 拿到的就是 npugraphify。 |
| `npugraphify_impl` | `torch_npu/npu/_graph_tree.py:328` 已实现，签名与 `cudagraphify_impl` 兼容，接受 `static_input_idxs / device_index / is_backward / is_inference / placeholders / constants / mutated_input_idxs` 等关键参数。 |
| Wrapper 主类 | `torch_npu/_inductor/codegen/wrapper.py:25 NPUWrapperCodeGen` 是 `PythonWrapperCodegen` 子类，继承了 partition 相关的所有方法（`codegen_partition_call`、`set_all_partition_names`、`generate_after_suffix` 中的 `Runner` 拼接等）。 |
| `partition_maps`、`Runner`、`recursively_apply_fns` | 全部在父类实现，NPU 自动获得。 |

### 8.2 关键差距（必须补的工作）

#### 缺口 #1 — Subgraph wrapper 不是 NPU 子类，丢失 NPU 特化逻辑（**严重**）

**位置**：`torch_npu/torch_npu/_inductor/codegen/wrapper.py:29-38`

```python
@staticmethod
def create(is_subgraph, subgraph_name, parent_wrapper, partition_signatures=None):
    if is_subgraph:
        return SubgraphPythonWrapperCodegen(subgraph_name, parent_wrapper, partition_signatures)
    return NPUWrapperCodeGen()
```

**问题**：partition 子图走的是**裸的** `SubgraphPythonWrapperCodegen`，不会继承 `NPUWrapperCodeGen` 的：
- `define_kernel` 里 `triton_heuristics.user_autotune → npu_triton_heuristics.user_autotune_npu` 替换
- `PrecomputedGrid → PrecomputedGridNpu`、`FixedGrid → FixedGridNpu`
- `NPUIndexTritonKernel.gen_triton_ext_imports()`
- `make_buffer_free` no-op
- `codegen_input_size_asserts` no-op
- `_use_static_aclnn_kernel` 的 `write_prefix`/`generate_return` 注入

**结果**：partition 子图里的 Triton kernel 走 PyTorch 默认 user_autotune，可能在 NPU 上 core dump；static aclnn kernel 也无法在 partition 内启用。

**修法**：定义 `NPUSubgraphWrapperCodegen(SubgraphPythonWrapperCodegen, NPUWrapperCodeGen)` 或单独子类，并在 `create` 中返回它：

```python
class NPUSubgraphWrapperCodegen(SubgraphPythonWrapperCodegen):
    def define_kernel(self, ...):
        # 复用 NPUWrapperCodeGen.define_kernel 的替换逻辑
    def write_prefix(self):
        super().write_prefix()
        # 复用静态 aclnn 的 prefix 注入
    ...

@staticmethod
def create(is_subgraph, ...):
    if is_subgraph:
        return NPUSubgraphWrapperCodegen(subgraph_name, parent_wrapper, partition_signatures)
    return NPUWrapperCodeGen()
```

#### 缺口 #2 — `is_cudagraph_unsafe_op` 的 NPU 不安全集合缺失

**位置**：`pytorch/torch/_inductor/utils.py:1214 FORBIDDEN_CUDAGRAPH_OPS` + `torch._C.Tag.cudagraph_unsafe`

**问题**：
- `FORBIDDEN_CUDAGRAPH_OPS` 是 CUDA/fbgemm 视角的硬编码白名单，没考虑 ACL Graph 的不可录制算子。NPU 上有些算子（涉及 host-side compile、动态 workspace 申请、stream 同步、ACL profiling 调用等）也无法被 NPUGraph 正确录制。
- `op-plugin` 中的 `npu::*` 自定义算子并未给 PyTorch OpOverload 打 `Tag.cudagraph_unsafe` 标签。
- `_unstable_customized_partition_wrapper` 也没有被 torch_npu 用到。

**结果**：partition 切分依据是 CUDA 视角，可能漏切（NPU 上 unsafe 但被当成 safe，capture 阶段失败）或多切（CUDA unsafe 但 NPU 实际可录制，浪费 cudagraph 收益）。

**修法**（任选其一或组合）：
1. 在 `torch_npu/_inductor/__init__.py` 启动时扩展 `FORBIDDEN_CUDAGRAPH_OPS`（它是 `frozenset`，需要重新 import patching 或 monkey-patch `is_cudagraph_unsafe_fx_node`）。
2. 给 op-plugin 中真正不能录制的 OpOverload 打上 `torch._C.Tag.cudagraph_unsafe`（推荐，最干净）。
3. 通过 `torch._inductor.config.custom_should_partition_ops = [...]` 让用户/torch_npu 默认配置注入 NPU 已知的 unsafe op 列表。
4. 同时维护一份 NPU "白名单减项"（CUDA 列表里有但 NPU 上其实安全的）以便最大化收益。

#### 缺口 #3 — `device_need_guard("npu")` 被 patch 成永远 False

**位置**：`torch_npu/_inductor/utils.py:41`

```python
torch._inductor.scheduler.device_need_guard = _return_false
```

**问题**：`update_graph_partition_default_device`（`scheduler.py:6667`）依赖 `device_need_guard` 决定是否生成 `codegen_device_guard_enter/exit`。当前补丁让它返回 False，即**多 partition 共享 default device context 时不生成任何 NPU device guard**。

**风险**：如果同一编译图在多个 NPU 设备上执行（多卡训练，每卡一份 compile），原本 60μs 进/20μs 出的 device guard 被省掉，可能导致 partition 被路由到错误的 NPU 设备（特别是 cross-device 输入到来时）。CUDA 上这是依靠 `cuCtxSetCurrent` 的；NPU 上需要 `aclrtSetDevice`。

**修法**：判定 NPU 是否需要 guard 应基于"当前 partition 入口/出口的设备是否与外层一致"，而不是简单 always-False。建议：
- 把 `_return_false` 改成 `lambda dev: dev == "npu"`，让 NPU 也走 device guard 路径；
- 同时确认 `NPUDeviceOpOverrides.device_guard(idx)` 与 `codegen_device_guard_enter/exit` 在 NPU codegen 链路上有正确实现。

#### 缺口 #4 — `cudagraph_unsafe_unbacked_ops` 没有 NPU 默认值

**位置**：`pytorch/torch/_inductor/scheduler.py:6019 _get_cudagraph_unsafe_unbacked_symints`

**问题**：该集合只在 `config.cudagraph_unsafe_unbacked_ops` 非空时生效。NPU 上某些产生 unbacked symint 的 fallback（例如自定义 `npu::*` shape inference）未被列出，dynamic shape 场景下可能出现"实际无法 cudagraph 的下游节点被错误地保留在 cudagraphable 段"。

**修法**：在 `torch_npu/_inductor/__init__.py` 启动时把 NPU 已知的"产生 unsafe unbacked symint"的 op 写到 `config.cudagraph_unsafe_unbacked_ops`。

#### 缺口 #5 — `npugraphify` 在 partition 视角下的语义验证

**位置**：`torch_npu/torch_npu/utils/_graph_tree.py:91-131 npugraphify` 与 `torch_npu/torch_npu/npu/_graph_tree.py:328 npugraphify_impl`

**问题**：
- `npugraphify` 内部根据 `config.triton.cudagraph_trees` 选择 `_graph_tree.npugraphify_impl` 或本文件里的"非-trees" `npugraphify_impl`。后者用 `torch.npu.NPUGraph()`、`torch.npu.Stream()`、`torch.npu.synchronize()`，与 CUDA 路径对称——但**partition 模式下每段 partition 都会单独走一次** `npugraphify_impl`，需要确认：
  1. 多个独立 NPUGraph 共享同一 `mempool_id` 时不会互相干扰；
  2. `npugraphify_impl` 在 capture 之前的 warmup（`model(list(static_inputs))`）允许 partition 段内 op 能在普通 stream 模式下正确执行（不会因为已经在 ACL Graph 上下文里而失败）；
  3. `static_input_idxs` 来自 `partition_metadata.static_input_idxs`，索引是 partition-local，需要与 `partition0_args = [...]` 的位置严格对齐（PyTorch 主干已经通过 `get_partition_cudagraph_metadata` 处理了——但 NPU 侧的 `npugraphify_impl` 必须假定它收到的是 partition-local 索引）。
- `_graph_tree.npugraphify_impl` 通过 `manager.add_function` 进入 NPU graph tree。Graph tree 的"父子"关系是按调用顺序构建的——在 partition 模式下，**多个 partition 共享同一个 manager 实例**，调用顺序就是 `Runner.call` 中 self.partitions[i] 被调用的顺序。需要确认 NPU graph tree 接受这种"由用户代码控制顺序"的多入口模式。

**修法**：为 partition 模式下的 `npugraphify_impl` 单独写一组 ST 用例，覆盖：
- 单段全 partition（应等价于无 partition 情况）；
- 含 CPU op 的多段（验证 inline 段不进入 ACL Graph）；
- 多次连续调用（验证 graph tree 复用）；
- 配合 dynamic shape；
- backward 段。

#### 缺口 #6 — `check_multiple_devices_or_any_cpu_nodes` 的 partition 兼容性

**位置**：`pytorch/torch/_inductor/cudagraph_utils.py:172` 与 `torch_npu/torch_npu/utils/_graph_tree.py:65`

**问题**：
- PyTorch 主干的版本会先 `if is_using_cudagraph_partition(): device_node_mapping.pop(torch.device("cpu"))`——partition 启用后允许 CPU 节点存在。
- torch_npu 在 `_apply_npugraph_tree_methods` 里把这个函数整体替换成了 NPU 自己的实现（`utils/_graph_tree.py:65`），但 NPU 版本**没有 `is_using_cudagraph_partition` 分支**，只受 `npu_config.npugraph_trees.disable_cpu_input_check` 控制。

**结果**：torch_npu 即便启用了 graph_partition，`check_multiple_devices_or_any_cpu_nodes` 在见到 CPU 节点时仍会返回 skip 消息，导致 cudagraph 整图被禁用，partition 路径被绕过。

**修法**：把 NPU 版的 `check_multiple_devices_or_any_cpu_nodes` 加上同样的 `if is_using_cudagraph_partition(): pop cpu` 逻辑（或改成尊重 inductor 主开关）。

#### 缺口 #7 — `cpp_wrapper` 与 `aot_mode` 的 NPU 适配

**位置**：`pytorch/torch/_inductor/compile_fx.py:702 maybe_disable_graph_partition`

**问题**：主干在 `cpp_wrapper or aot_mode` 时强制关闭 partition。NPU 当前 AOTI/cpp_wrapper 路径走 `CppWrapperNpu`，无法享受 partition 收益。

**修法**：长期方向是给 cpp_wrapper 实现 partition 支持（需要 codegen `Runner` 的 C++ 等价物）。短期接受这个限制即可，但应在 NPU 文档显式说明：cpp_wrapper / AOTI 场景不进入 partition 路径。

#### 缺口 #8 — `_unstable_customized_partition_wrapper` 的潜在收益

**位置**：`pytorch/torch/_inductor/utils.py:4251`

**机会点**：torch_npu 可以选择不走 `npugraphify`，而是通过这个钩子直接把每段 partition 包装成 ACL Graph / torchair 的 GE Graph / Inductor 之外的执行模型。优势：
- 避开 `cudagraphify_impl` 中 CUDA-shaped 的 warmup/capture/replay 模板；
- 能拿到 `(num_partitions, partition_index)` 元数据，对首尾段做特殊处理（比如把首段的输入 H2D 拷贝吸收掉，把尾段的输出 D2H 同步合并）；
- 方便接 NPU 自己的 graph executor。

**修法**：作为 R&D 选项保留，不一定必做。但这是 partition 给硬件后端留的最大灵活度入口，值得评估。

#### 缺口 #9 — 测试基础设施

torch_npu 现有 ACL Graph 测试集中在算子级（`aclgraph_test_framework`）和 backend 级（`backends.npugraphs`），**没有覆盖 inductor partition 路径**。需要新增：
- `test_inductor_graph_partition_npu.py`：覆盖上面缺口 #5 列出的 5 类用例；
- 性能基线：partition on / off 的端到端对比；
- 切段计数断言：`counters["inductor"]["cudagraph_partitions"]` 在固定模型上应稳定。

### 8.3 适配工作量与优先级建议

| 优先级 | 缺口 | 估计工作量 | 阻塞 partition 落地? |
|---|---|---|---|
| P0 | #6 `check_multiple_devices_or_any_cpu_nodes` 加 partition 分支 | 小 | 是（不改 partition 路径根本进不来） |
| P0 | #1 `NPUSubgraphWrapperCodegen` 子类 | 中 | 是（subgraph kernel 会跑挂） |
| P0 | #5 `npugraphify_impl` 在 partition 下的语义验证 + ST | 中 | 是（runtime 正确性） |
| P1 | #2 NPU unsafe op 集合 / `Tag.cudagraph_unsafe` 标注 | 中-大 | 否，但影响切段质量 |
| P1 | #3 `device_need_guard` 的 NPU 修正 | 小 | 否，但多卡场景需要 |
| P2 | #4 `cudagraph_unsafe_unbacked_ops` NPU 默认值 | 小 | 否 |
| P2 | #9 测试基础设施 | 中 | 否，但回归保护必需 |
| P3 | #7 cpp_wrapper / AOTI 的 partition | 大 | 否，长期方向 |
| P3 | #8 `_unstable_customized_partition_wrapper` 替代方案 | 大 | 否，R&D 探索 |

---

## 9. 文件索引（Appendix）

### 9.1 PyTorch 主干相关文件

| 文件 | 层 | 责任 |
|---|---|---|
| `pytorch/torch/_inductor/scheduler.py` | Scheduler | `should_partition`、`graph_partition`、`get_graph_partition_signature`、`compute_graph_partition_maps`、`reorder_for_minimizing_partition`、`_codegen_partitions`、`_codegen_partition_wrapper`、`update_graph_partition_default_device` |
| `pytorch/torch/_inductor/ir.py` | IR | `GraphPartitionSignature` dataclass |
| `pytorch/torch/_inductor/utils.py` | 公共工具 | `GraphPartitionMap`、`FORBIDDEN_CUDAGRAPH_OPS`、`is_cudagraph_unsafe_op`、`is_cudagraph_unsafe_fx_node`、`is_using_cudagraph_partition`、`is_codegen_graph_partition_subgraph`、`CUDAGraphWrapperMetadata`、`_unstable_customized_partition_wrapper`、`set_customized_partition_wrappers`、`GPU_TYPES`、`device_need_guard` |
| `pytorch/torch/_inductor/cudagraph_utils.py` | Cudagraph 桥接 | `get_partition_cudagraph_metadata`、`CudagraphMetadata`、`PlaceholderInfo`、`check_multiple_devices_or_any_cpu_nodes` |
| `pytorch/torch/_inductor/output_code.py` | 编译产物 | `CompiledFxGraph.partition_maps`、`cudagraph_partition_post_compile`、`post_compile` 中的 partition 分支 |
| `pytorch/torch/_inductor/codegen/wrapper.py` | Wrapper codegen | `PythonWrapperCodegen.write_launcher_fn_call_get_indent`、`codegen_partition_call`、`define_subgraph_launcher_fn`、`set_all_partition_names`、`generate_after_suffix`、`SubgraphPythonWrapperCodegen` |
| `pytorch/torch/_inductor/compile_fx.py` | 编译入口 | `cudagraphify`、`cudagraphify_impl`、`maybe_disable_graph_partition`、partition 相关的 cudagraphs 检查跳过分支 |
| `pytorch/torch/_inductor/config.py` | 配置 | `graph_partition`、`reorder_for_reducing_graph_partitions`、`custom_should_partition_ops`、`cudagraph_unsafe_unbacked_ops`、`triton.cudagraphs` |
| `pytorch/torch/_inductor/cudagraph_trees.py` | Cudagraph 运行时 | `cudagraphify_impl` (trees 版本) |

### 9.2 torch_npu 现状相关文件

| 文件 | 层 | 责任 / 现状 |
|---|---|---|
| `torch_npu/torch_npu/_inductor/__init__.py` | 注册 | 调 `patch_is_gpu`、注册 `NPUWrapperCodeGen`、`NPUTritonScheduling` |
| `torch_npu/torch_npu/_inductor/codegen/wrapper.py` | Wrapper | `NPUWrapperCodeGen` 主类；**未实现 NPU 版 SubgraphWrapper（缺口 #1）** |
| `torch_npu/torch_npu/_inductor/utils.py` | Patch | `patch_is_gpu`（缺口 #3 来源）、`patch_has_triton`、`disable_foreach` |
| `torch_npu/torch_npu/utils/_graph_tree.py` | Inductor 桥接 | `npugraphify`、`npugraphify_impl`、`_apply_npugraph_tree_methods`（含 cudagraphify monkey-patch 与 `check_multiple_devices_or_any_cpu_nodes` 替换，**缺口 #6 来源**） |
| `torch_npu/torch_npu/npu/_graph_tree.py` | 运行时 graph tree | `npugraphify_impl`、`NPUGraphTreeManager`、`add_function`（partition 模式下需验证，**缺口 #5**） |
| `torch_npu/torch_npu/csrc/core/npu/NPUGraph.cpp` | C++ | NPUGraph 录制/回放 |
| `torch_npu/torch_npu/__init__.py` | 启动 | 调 `_apply_npugraph_tree_methods()` |

---

## 10. 结论速览

> torch_npu 跑 inductor `graph_partition` 的"基础设施"已经存在 70%（cudagraphify monkey-patch、npugraphify_impl、is_gpu 扩展、wrapper 主类继承），但**有 3 个 P0 缺口必须补**才能跑通：
>
> 1. **`check_multiple_devices_or_any_cpu_nodes` 加 partition 分支**——否则 partition 路径根本进不来。
> 2. **NPU 子图 wrapper 类**——否则 partition subgraph 里的 Triton kernel 会丢失 NPU 特化（`user_autotune_npu`、`PrecomputedGridNpu`、static aclnn 等）。
> 3. **`npugraphify_impl` 在 partition 多入口下的正确性验证 + 配套 ST**——保证 runtime 不出锅。
>
> 之后再处理 P1 的"切段质量"问题（NPU unsafe op 集合、device guard 修正），最后是 P2/P3 的优化与长期方向（cudagraph_unsafe_unbacked_ops、cpp_wrapper 支持、自定义 wrapper 入口）。
