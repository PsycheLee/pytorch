# aclgraph 代码走读指引

> 目的：按模块列出 torch_npu 中 aclgraph 特性涉及的核心源码文件，每条只做简短职责介绍，便于点开即读。
> 路径约定：所有引用均使用从 git 仓库根目录开始的完整相对路径。`torch_npu/` 在仓库根，`third_party/op-plugin/` 是子仓库。

---

## 版本锚点

| 仓库 | Commit | 分支 | version | Commit 日期 |
|---|---|---|---|---|
| `torch_npu` | `03abcbf11db8da540ea76b1fb1068a9b34161434` | `pta_add_pin_memory_pool_20260408` | `2.12.0` | `2026-04-13` |
| `third_party/op-plugin` | `8b749be8fa5c2815b0fc787cf008f11c37ad9b94` | `HEAD`（detached） | — | `2026-04-10` |

文档生成日期：`2026-04-16`

> 如果你的代码与上表 commit 不一致，请用表中给出的函数/类名 grep 重新定位。

---

## 阅读顺序总览

```
[1] aclgraph 基础接口        —— Python API → pybind → C++ NPUGraph 类
[2] aclgraph 私有内存池      —— CachingAllocator 如何把 capture 期间的分配隔离到 PrivatePool
[3] aclgraph 随机数设计      —— PhiloxNpuState / NPUGeneratorState 如何在 capture/replay 下保持正确性
[4] graph tree               —— torch.compile 下多图树形复用内存池的运行时
[5] 涉及随机数的算子适配     —— op-plugin 里哪些 kernel 已经走了 philox_npu_state
[6] torch.compile npugraphs  —— dynamo/inductor 后端如何衔接到 [4]
```

建议按 1 → 2 → 3 先把底座读完，再看 4 → 6 的编译栈集成，5 作为 3 的落地样例随时回查。

---

## 1. aclgraph 基础接口

| 文件 | 核心接口 | 核心内容 |
|---|---|---|
| `torch_npu/npu/graphs.py` | `graph_pool_handle()`, `class NPUGraph`, `class graph`, `make_graphed_callables()` | Python 对外 API：`NPUGraph` 继承 `torch_npu._C._NPUGraph`；`graph` 是 capture 上下文管理器；`make_graphed_callables` 做 autograd 兼容的图化封装。 |
| `torch_npu/csrc/npu/Graph.cpp` | `_graph_pool_handle`, `_graph_task_group_*`, `shared_ptr_class_<NPUGraph>` | pybind11 绑定层。顶部绑定自由函数；底部把 `NPUGraph` 暴露为 `_NPUGraph`，绑定 `capture_begin/capture_end/replay/reset/pool/debug_dump` 等方法。 |
| `torch_npu/csrc/core/npu/NPUGraph.h` | `struct NPUGraph`, `register_generator_state()`, `capture_begin()`, `capture_end()`, `replay()`, `reset()`, `pool()` | C++ 侧 graph 对象定义：持有 `mempool_id_`、`captured_generator_states_`（生成器状态表）、aclmdlRI 执行句柄。 |
| `torch_npu/csrc/core/npu/NPUGraph.cpp` | 同上 | 上述方法的实现。 |
| `torch_npu/csrc/core/npu/NPUGraphsUtils.h` / `.cpp` | `currentStreamCaptureStatus()` 等 | capture 状态工具（查询 stream 是否在 capture、必要时强制 sync 等），算子 kernel 借此判断"当前是否处于图捕获中"。 |

## 2. aclgraph 私有内存池

| 文件 | 核心接口 | 核心内容 |
|---|---|---|
| `torch_npu/csrc/core/npu/NPUCachingAllocator.h` | `beginAllocateToPool()`, `endAllocateToPool()`, `releasePool()` | DeviceCachingAllocator 的对外接口声明。 |
| `torch_npu/csrc/core/npu/NPUCachingAllocator.cpp` | `struct PrivatePool`, `captures_underway`, `beginAllocateToPool()`, `endAllocateToPool()`, `releasePool()` | 私有池核心实现。`captures_underway` 跟踪正在录制的 mempool 与 filter；allocate/free 路径检查该向量把分配路由到 `graph_pools`，capture 结束后 `releasePool` 回收。 |
| `torch_npu/csrc/npu/NPUPluggableAllocator.cpp` / `.h` | `beginAllocateToPool()`, `endAllocateToPool()`, `releasePool()` | 可插拔分配器包装层，透传私有池操作，让自定义分配后端也能参与 graph capture。 |

## 3. aclgraph 随机数设计

| 文件 | 核心接口 | 核心内容 |
|---|---|---|
| `torch_npu/csrc/aten/NPUGeneratorImpl.h` | `struct PhiloxNpuState`, `struct NPUGeneratorState`, `register_graph()`, `unregister_graph()`, `capture_prologue()`, `capture_epilogue()`, `philox_npu_state()` | 双模 Philox 状态。非 capture 下 `PhiloxNpuState` 直接装 (seed, offset)；capture 下装 (seed_tensor\*, offset_extragraph\*, offset_intragraph)，让 kernel 从 tensor 读 offset，支持 replay 时换新种子。 |
| `torch_npu/csrc/aten/NPUGeneratorImpl.cpp` | `capture_prologue()`, `capture_epilogue()`, `graphsafe_set_state()` | 上述接口的实现：`capture_prologue` 置零 `offset_intragraph_`；`capture_epilogue` 返回 wholegraph_increment；`graphsafe_set_state` 支持 replay 前重设种子。 |
| `torch_npu/csrc/core/npu/NPUGraph.h` | `captured_generator_states_` | `NPUGraph` 侧登记所有参与本次 capture 的 generator state 及其 wholegraph_increment，replay 时统一做 offset 推进。 |

## 4. graph tree

| 文件 | 核心接口 | 核心内容 |
|---|---|---|
| `torch_npu/npu/_graph_tree.py` | `class TreeManagerContainer`, `npugraphify_impl()`, `npugraphify()`, `class NPUWarmupNode`, `class NPUGraphNode`, `class NPUGraphTreeManager` | NPU graph trees 主体：`TreeManagerContainer` 按设备持有 manager；`NPUWarmupNode` 负责预热不录图；`NPUGraphNode` 是一棵树上的 capture 节点，管理 input/output 别名、live tensor、checkpoint；`NPUGraphTreeManager` 管理录制 ↔ 执行状态机与跨调用内存复用。 |
| `torch_npu/npu/_graph_tree_analyse.py` | — | `_graph_tree.py` 的带注释分析版本，阅读时作为对照。 |

## 5. 涉及随机数的算子（op-plugin/opapi）

真正通过 `philox_npu_state` 接入 graph-safe RNG 的算子都在 op-plugin 的 `opapi/` 目录下。

| 文件 | 核心接口 | 核心内容 |
|---|---|---|
| `third_party/op-plugin/op_plugin/ops/opapi/NativeDropoutKernelNpuOpApi.cpp` | `philox_npu_state(10)` | native dropout，取 seed/offset 实现 graph-safe 随机 mask。 |
| `third_party/op-plugin/op_plugin/ops/opapi/NormalKernelNpuOpApi.cpp` | `philox_npu_state(10)` | normal 分布采样。 |
| `third_party/op-plugin/op_plugin/ops/opapi/UniformKernelNpuOpApi.cpp` | `philox_npu_state(10)` | uniform 分布采样。 |
| `third_party/op-plugin/op_plugin/ops/opapi/RandomKernelNpuOpApi.cpp` | `philox_npu_state(10)` | random\_/randint 等基础随机 op。 |
| `third_party/op-plugin/op_plugin/ops/opapi/MultinomialKernelNpuOpApi.cpp` | `philox_npu_state(10)` | multinomial 采样。 |
| `third_party/op-plugin/op_plugin/ops/opapi/TopKTopPSampleKernelNpuOpApi.cpp` | `philox_npu_state(10)` | TopK-TopP 采样（LLM 采样链路）。 |
| `third_party/op-plugin/op_plugin/ops/opapi/FlashAttentionKernelNpuOpApi.cpp` | `philox_npu_state(0)`, `philox_npu_state(10)` | FlashAttention dropout 路径，capture 下走 graph-safe offset。 |

## 6. torch.compile "npugraphs" 后端接口

| 文件 | 核心接口 | 核心内容 |
|---|---|---|
| `torch_npu/utils/_graph_tree.py` | `npugraph_mark_step_begin()`, `npugraphify()`, `npugraphify_impl()`, `npugraphs()`, `class NpugraphsBackend`, `_apply_npugraph_tree_methods()` | torch.compile 侧入口：`NpugraphsBackend` 注册为 dynamo 后端；`_apply_npugraph_tree_methods` 把 inductor 的 `cudagraphify` monkey-patch 成 `npugraphify`，再委托给模块 4 的 `NPUGraphTreeManager`。 |
| `torch_npu/_inductor/` | — | 目录内是 inductor 的 NPU 编译适配（lowering / codegen / runtime），与 npugraphs 后端互相独立，但上面那层 monkey-patch 让二者衔接。 |
