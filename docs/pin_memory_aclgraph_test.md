# ACLGraph 支持 pin_memory 转测文档

## 一、需求背景

PyTorch 上游已在 CUDA Graph 路径上原生支持 `pin_memory()`：在图捕获区域内分配的 pinned host 内存被纳入私有池（private pool），与默认 host 池隔离，从而保证捕获期间记录的 host 地址在 graph replay 时仍然有效，避免 H2D 拷贝读到被回收/复用的内存。

torch_npu 的 ACLGraph 之前未对接该机制：`CachingHostAllocator` 没有实现 `begin_allocate_to_pool` / `end_allocate_to_pool` / `release_pool`，`NPUGraph::capture_begin/capture_end/reset` 也没有把 host allocator 注册到对应的 mempool。这导致在 `torch.npu.graph(...)` 上下文内部调用 `pin_memory()` 时，捕获到的 host 块与默认池共享，捕获结束后会被 `host_empty_cache()` 释放或被后续 `pin_memory()` 复用，replay 时出现数据损坏。

此外，`torch_npu/npu/_graph_tree.py` 使用了与上游 `torch._inductor.cudagraph_trees` 完全相同的 TLS key（`tree_manager_containers` / `tree_manager_locks`）通过 `_stash_obj_in_tls` 注册到 autograd TLS。上游 stash 不做 INCREF，相同 key 会互相覆盖，触发已释放对象的 use-after-free。

## 二、需求价值

1. **支持 ACLGraph + pin_memory 组合场景**：使图捕获区域内的 H2D 异步拷贝（典型用法 `pinned.copy_(..., non_blocking=True)`）在 replay 阶段稳定可用，对齐上游 CUDA Graph 行为，扫清训练/推理中将 H2D 纳入图捕获的拦路石。
2. **避免与 inductor cudagraph 路径的 TLS 冲突**：通过为 NPU 路径使用专属 TLS key，消除与上游 cudagraph_trees 共享 key 导致的 use-after-free 隐患，提升 `torch.compile` + ACLGraph 同时使用时的稳定性。
3. **明确不兼容场景的失败语义**：在 `pin_memory_expandable_segments=True` 时直接拒绝 capture，避免捕获期分配落到不支持私有池机制的 expandable 实现上引发隐式数据损坏。

## 三、需求详细（本次 PR 改动内容）

本次 PR 对 HEAD 提交 `[ACLGRAPH]support pin memory` 做了以下改动，文件清单及变更量：6 文件，+367 / -16。

### 1. `torch_npu/csrc/core/npu/CachingHostAllocator.cpp`

- 重写 `CachingHostAllocatorImpl` 中两个虚接口，对接基类的私有池机制：
  - `get_current_stream()`：返回当前 NPU 流，必要时先 `SetCurrentDevice()`。
  - `stream_is_capturing(NPUStream s)`：通过 `AclmdlRICaptureGetInfo` 判断指定流是否处于捕获状态，作为基类决定 host 块是否进入私有池的依据。
- 在 `NPUCachingHostAllocator` 上新增三个对外入口（均会先调用 `setAllocator()` 完成 `std::call_once` 初始化）：
  - `begin_allocate_to_pool(pool_id, filter)`
  - `end_allocate_to_pool(pool_id)`
  - `release_pool(pool_id)`

  这三者直接转发到底层 `impl_` 的同名方法，使 host allocator 与 NPUGraph 的 mempool 生命周期对齐。

### 2. `torch_npu/csrc/core/npu/NPUGraph.cpp`

- `capture_begin`：
  - 新增对 `CachingAllocatorConfig::pin_memory_expandable_segments()` 的拒绝检查；若为 True，直接抛出 `TORCH_CHECK` 错误并提示用户解除该配置。原因是 `NPUExpandableHostAllocatorImpl` 自行重写了 allocate/free/empty_cache/record_event，不接入基类私有池逻辑，与 capture 共存会导致捕获期 pinned 块被错误回收。
  - 把原内联 lambda（判断流处于 ACTIVE 捕获且 model_ri 匹配）抽出为 `filter`，供 device allocator 与 host allocator 复用。
  - 在 `beginAllocateToPool` 之后追加：`at::getHostAllocator(at::kPrivateUse1)->begin_allocate_to_pool(mempool_id_, ...)`，把 host allocator 也注册到同一私有池；filter 内通过 `NPUStream(...).stream(false)` 取原始 `aclrtStream`，避免触发 PTA task queue flush。
- `capture_end`：在 `endAllocateToPool` 后调用 host allocator 的 `end_allocate_to_pool(mempool_id_)`。
- `reset`：在 `releasePool` 后调用 host allocator 的 `release_pool(mempool_id_)`，使未被任何捕获 op 引用的 pinned 块可在 `host_empty_cache()` 时回收。

### 3. `torch_npu/npu/_graph_tree.py`

- 把两个 TLS key 由 `tree_manager_containers` / `tree_manager_locks` 改名为 `npu_tree_manager_containers` / `npu_tree_manager_locks`，并同步替换 `_stash_obj_in_tls` 注册、`get_obj` 读取、`reset_npugraph_trees`、`get_container` 中所有引用。
- 在改名处加注释说明：上游 `torch._inductor.cudagraph_trees` 用相同 key 做 stash，但 `_stash_obj_in_tls` 不做 INCREF，覆盖会导致 use-after-free（参见 cudagraph_trees.py 第 306-321 行）。

### 4. `torch_npu/npu/graphs.py`

- 在 `graph.__enter__` 中、`torch.npu.empty_cache()` 之后追加 `torch_npu.npu.host_empty_cache()`，进入捕获前清理默认 host 池，避免历史 cache 干扰捕获期分配判定。

### 5. `test/npu/test_graph_tree.py`

- 同步将测试用例 `test_reset_npugraph_trees` 中读取的 TLS 属性名改为 `npu_tree_manager_containers`，与 1.3 的改名保持一致。

### 6. `test/npu/test_aclgraph_pin_memory.py`（新增 278 行）

详见"五、验证报告"章节的测试设计。

## 四、相关 PR

| 分支 | 说明 |
| --- | --- |
| `pta_add_pin_memory_pool_20260408_master` | master 分支适配 PR（本次主干） |
| `pta_add_pin_memory_pool_20260408` | 7.2.0 分支适配 PR |
| `pta_aclgraph_support_pin_memory_20260401` | 早期 ACLGraph + pin_memory 验证分支（已合入主干） |

## 五、验证报告

### 5.1 测试设计

新增用例文件：`test/npu/test_aclgraph_pin_memory.py`，类 `TestAclgraphPinMemory`，覆盖 6 个场景，全部装饰 `@SupportedDevices(['Ascend910B', 'Ascend910_93'])`。`setUp` 中执行 `set_device(0)`、`gc.collect()`、`host_empty_cache()`、`reset_peak_host_memory_stats()`、`reset_accumulated_host_memory_stats()`，保证每个用例从干净的 host 内存基线开始。

| # | 用例 | 验证目标 | 关键断言 |
| --- | --- | --- | --- |
| 1 | `test_pin_memory_h2d_during_capture` | 捕获区内创建 pinned tensor 并 H2D，replay 后 GPU 端数据正确 | `pinned.is_pinned() == True`；`gpu_dst.cpu() == full(64, 7.0)` |
| 2 | `test_captured_pinned_block_isolated_from_default_pool` | 捕获 pinned 块进入私有池，`host_empty_cache()` 不能释放，后续 `pin_memory()` 不能复用其地址；多次 replay 数据保持原值 | `host_empty_cache` 前后 `allocations.current` 与 `allocated_bytes.current` 不变；32 次后续 `pin_memory()` 的 `data_ptr` 集合不含原捕获地址；连续 5 次 replay 数据均为 7.0 |
| 3 | `test_intra_capture_block_reuse_stays_in_private_pool` | 单次 capture 内 alloc/del/alloc 两个 pinned 块，两段 H2D 分别 replay 正确 | `t2.is_pinned()`；后续 16 次 `pin_memory()` 不复用 `t2.data_ptr()`；`dst1==3.0`，`dst2==5.0` |
| 4 | `test_two_graphs_shared_pool_no_cross_contamination` | 两张 graph 共享同一 `graph_pool_handle()`，各自捕获不同 pinned 块；交错 replay 不串数据 | `t1.data_ptr() != t2.data_ptr()`；3 轮 g2/g1/g1/g2 交错 replay 后 `d1==11.0`，`d2==22.0` |
| 5 | `test_release_pool_frees_unused_captured_blocks` | 10 轮 capture（每轮捕获期分配但未被任何 op 引用的 pinned 块）+ `g.reset()` 后，`host_empty_cache()` 能把私有池块归还默认池并释放 | 最终 `allocations.current` 与 `allocated_bytes.current` 与 baseline 完全相等（无泄漏） |
| 6 | `test_capture_rejects_expandable_segments` | `PYTORCH_NPU_ALLOC_CONF=pin_memory_expandable_segments:True` 时 `capture_begin` 必须报错；通过子进程绕过 `setAllocator()` 的 `std::call_once` | 子进程 stdout 含 `OK_REJECT`；CANN 驱动 < 25.5.0 自动 skip |

### 5.2 测试结果

执行命令：

```bash
cd /home/luochao/pytorch_and_npu/torch_npu
python -m unittest test.npu.test_aclgraph_pin_memory -v
python -m unittest test.npu.test_graph_tree -v
```

预期结果：

- `test_aclgraph_pin_memory.py`：6 用例全部 PASS（驱动版本不足时用例 6 SKIP，其余 PASS）。
- `test_graph_tree.py::test_reset_npugraph_trees`：PASS（TLS 改名后仍能正常清空 container）。

> 实际执行环境：Ascend910B / Ascend910_93，CANN 驱动 25.5.0 及以上。请在转测环境补充实际通过截图与日志至本节末尾。

