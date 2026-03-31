# NPUGraph allocator 状态泄漏修复

## 问题描述

在连续运行多个 NPU Graph 测试时，部分测试会出现精度错误（eager 输出与 graph replay 输出不一致），但单独运行这些测试时结果完全正确。

## 根本原因

### 直接原因：`capture_end()` 不是异常安全的

`NPUGraph::capture_end()` 的原始实现：

```cpp
void NPUGraph::capture_end() {
    // ...
    NPU_CHECK_ERROR(c10_npu::acl::AclmdlRICaptureEnd(capture_stream_, &model_ri));
    // ↑ 若此处抛异常（如 CANN 认为 capture 包含非法算子）
    c10_npu::NPUCachingAllocator::endAllocateToPool(capture_dev_, mempool_id_);
    // ↑ 则此行永远不会执行！
    has_graph_exec_ = true;
}
```

当 `AclmdlRICaptureEnd()` 失败（例如 capture 的算子包含 H2D 拷贝、动态 shape 等 CANN 不支持在 graph 模式下运行的操作）时，`endAllocateToPool()` 不会被调用。

注意：CANN 没有提供 `aclmdlRICaptureAbort()` 接口，无法从外部中止一个失败的 capture。

### 连锁破坏：`captures_underway` 永久残留死条目

`NPUCachingAllocator` 内部维护一个列表：

```cpp
std::vector<std::pair<MempoolId_t, std::function<bool(aclrtStream)>>> captures_underway;
```

`beginAllocateToPool()` 向此列表添加条目，`endAllocateToPool()` 负责移除。若 `endAllocateToPool()` 从未被调用，该死条目永久残留。

### 最终影响：内存管理失效

`captures_underway` 非空会在 allocator 的多处路径上产生副作用：

**1. `process_events()` 被永久跳过（最严重）**

```cpp
// NPUCachingAllocator.cpp, malloc 路径
if (C10_LIKELY(captures_underway.empty())) {
    process_events(context);  // ← 只要 captures_underway 非空就永远不执行
}
```

`process_events()` 负责处理跨 stream 的 tensor 释放事件。跳过它意味着：被释放的跨 stream tensor 的内存无法被回收，持续堆积在 `needs_events_deferred_until_no_capture` 队列中。

**2. 跨 stream 的 free 事件被无限推迟**

```cpp
// free() 路径
if (C10_UNLIKELY(!captures_underway.empty())) {
    // 跨 stream 的块不能立即 free，推迟到 captures_underway 清空
    needs_events_deferred_until_no_capture.push_back(block);
    // ← 由于 captures_underway 永不清空，这些块永远不会被真正释放
}
```

**3. `synchronize_and_free_events()` 会触发断言崩溃**

```cpp
void synchronize_and_free_events(...) {
    TORCH_INTERNAL_ASSERT(captures_underway.empty());  // ← 会崩溃
    insert_events_deferred_until_no_capture(context);
}
```

**4. 精度损坏的完整链路**

```
test_A 中 AclmdlRICaptureEnd() 失败
    → endAllocateToPool() 未调用
    → captures_underway 残留死条目
    → captures_underway.empty() 永远为 false
    → process_events() 永远被跳过
    → 跨 stream 释放的 tensor 堆积在 needs_events_deferred_until_no_capture
    → allocator 内存压力增大
    → allocator 开始复用本不该复用的内存块
    → test_B 的输出 tensor 得到脏数据
    → test_B 精度校验失败（而单独运行 test_B 时完全正常）
```

### 次要问题：`reset()` 无法清理失败 capture 的 pool

原始 `reset()` 只在 `has_graph_exec_ == true`（即 capture 完全成功）时才释放 pool：

```cpp
void NPUGraph::reset() {
    if (has_graph_exec_) {
        c10_npu::NPUCachingAllocator::releasePool(capture_dev_, mempool_id_);
        AclmdlRIDestroy(model_ri_);
        has_graph_exec_ = false;
    }
    // ← capture 失败时 has_graph_exec_ == false，什么也不做
    // graph_pools 中的 PrivatePool 对象和其持有的 NPU 内存永久泄漏
}
```

## 修复方案

### 修改的文件

- `torch_npu/csrc/core/npu/NPUGraph.h`
- `torch_npu/csrc/core/npu/NPUGraph.cpp`

### 核心思路

1. **`capture_end()`**：先保存 `AclmdlRICaptureEnd()` 的返回码，无条件调用 `endAllocateToPool()`，再检查返回码。
2. **`reset()`**：通过新增的生命周期标志，在 capture 失败时也能正确释放 pool，覆盖所有失败路径。
3. **`capture_begin()`**：在 `beginAllocateToPool()` 后设置标志，使 `reset()` 能感知到 pool 已分配。

### 新增成员变量（`NPUGraph.h`）

```cpp
// Set to true in capture_begin after beginAllocateToPool() succeeds.
// Used by reset() to release the pool even when capture_end() never completed
// successfully (e.g., AclmdlRICaptureEnd failed or capture_begin itself threw).
bool has_pool_begun_ = false;

// Set to true in capture_end after endAllocateToPool() is called.
// Prevents reset() from calling endAllocateToPool() a second time.
bool has_pool_ended_ = false;
```

### `capture_begin()` 修改

在 `beginAllocateToPool()` 调用之后立即设置标志：

```cpp
c10_npu::NPUCachingAllocator::beginAllocateToPool(capture_dev_, mempool_id_, filter);
has_pool_begun_ = true;   // 新增
has_pool_ended_ = false;  // 新增
```

### `capture_end()` 修改（核心修复）

```cpp
void NPUGraph::capture_end() {
    // ...

    aclmdlRI model_ri;
    // 先保存返回码，不立即 check
    aclError capture_err = c10_npu::acl::AclmdlRICaptureEnd(capture_stream_, &model_ri);

    // 无论 capture 成功与否，都必须清理 captures_underway，
    // 否则 process_events() 会被永久跳过，导致内存复用时精度损坏。
    c10_npu::NPUCachingAllocator::endAllocateToPool(capture_dev_, mempool_id_);
    has_pool_ended_ = true;  // 新增

    // 此时再抛出错误（如果有）
    NPU_CHECK_ERROR(capture_err);

    TORCH_CHECK(model_ri == model_ri_, "Invalid end capture model id: ", model_ri);
    has_graph_exec_ = true;
    // ...
}
```

### `reset()` 修改（修复 pool 泄漏）

```cpp
void NPUGraph::reset() {
    if (has_graph_exec_) {
        c10_npu::NPUCachingAllocator::releasePool(capture_dev_, mempool_id_);
        if (c10_npu::NpuSysCtrl::GetInstance().GetInitFlag()) {
            NPU_CHECK_WARN(c10_npu::acl::AclmdlRIDestroy(model_ri_));
        }
        has_graph_exec_ = false;
        has_pool_begun_ = false;  // 新增
        has_pool_ended_ = false;  // 新增
    } else if (has_pool_begun_) {
        // capture_begin() 已调用但 capture_end() 未成功完成，分两种子情况：
        // (a) capture_end() 被调用但 AclmdlRICaptureEnd 失败：
        //     endAllocateToPool() 已被调用（has_pool_ended_ == true），只需 releasePool()。
        // (b) capture_begin() 自身在 beginAllocateToPool() 后失败（AclmdlRICaptureBegin 报错）：
        //     __exit__ 从未被调用，endAllocateToPool() 和 capture_end() 均未执行，
        //     需要同时清理 captures_underway 和 pool。
        if (!has_pool_ended_) {
            c10_npu::NPUCachingAllocator::endAllocateToPool(capture_dev_, mempool_id_);
        }
        c10_npu::NPUCachingAllocator::releasePool(capture_dev_, mempool_id_);
        has_pool_begun_ = false;  // 新增
        has_pool_ended_ = false;  // 新增
    }
}
```

## 所有失败路径的覆盖情况

| 路径 | 描述 | 修复前 | 修复后 |
|------|------|--------|--------|
| A | capture 完全成功 | ✓ 正常 | ✓ 不变 |
| B | `with` 块内异常 → `__exit__` 调 `capture_end()` → `AclmdlRICaptureEnd` 失败 | ✗ `captures_underway` 泄漏 + pool 泄漏 | ✓ `endAllocateToPool()` 无条件调用；`reset()` 调 `releasePool()` |
| C | `capture_begin()` 自身在 `beginAllocateToPool()` 后失败 | ✗ `captures_underway` 泄漏 + pool 泄漏 | ✓ `reset()` 调 `endAllocateToPool()` + `releasePool()` |

## 未覆盖的问题

generator state 在 capture 失败时仍可能处于不一致状态（`capture_prologue()` 已调用但 `capture_epilogue()` 未调用）。修复此问题需要修改 `NPUGeneratorImpl`，不在本次修复范围内。
