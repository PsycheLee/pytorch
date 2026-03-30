# TASK_QUEUE_ENABLE=1 场景下 ACLGraph 多流捕获内存池错配问题修复方案评审

## 一、背景描述

### 1.1 问题现象

当环境变量 `TASK_QUEUE_ENABLE=1` 时，ACLGraph 在**多流捕获**（multi-stream capture）场景下出现：
- 内存被错误分配到**默认内存池**（default pool）而非**图捕获专属内存池**（graph capture pool）
- 图 replay 时复用了错误池的地址，导致**踩内存**（memory corruption）、段错误或计算结果异常

### 1.2 根因分析

**内存池路由机制：** `NPUCachingAllocator::get_pool()` 在每次 `malloc` 时，遍历 `captures_underway` 列表，调用每个捕获注册的 **filter callback** 判断当前 stream 是否处于 capture 状态：

```cpp
// NPUCachingAllocator.cpp — get_pool()
if (C10_UNLIKELY(!captures_underway.empty())) {
    for (auto &entry : captures_underway) {
        if (entry.second(stream)) {           // ← filter callback
            return graph_pools[entry.first];  // → 捕获池
        }
    }
}
return default_pool;                          // → 默认池
```

**filter callback（NPUGraph.cpp:196-202）** 通过 `AclmdlRICaptureGetInfo(stream)` 查询该 stream 的 capture 状态来做判定。

**TASK_QUEUE 引入的两级流水：** 当 `TASK_QUEUE_ENABLE=1` 时，`wait_stream` 操作实际通过 `LaunchWaitEventTask` **入队到 task queue**，并非立即在设备上执行。这导致了以下时序问题：

```
时间线 →

主流 (capture stream):   [op A] ─── wait_event 入队 ──────────────→ ...
                                         │
                                         │ task queue 尚未 dequeue
                                         ▼
副流 (side stream):      ─────────────── [op B: malloc] ────────→ ...
                                              │
                                              ▼
                                    filter callback 查询 side stream
                                    此时 wait_event 还在 task queue 中
                                    side stream 的 capture 状态 = INACTIVE
                                              │
                                              ▼
                                    分配到 → 默认池 ✗（应该去捕获池）
```

**核心矛盾：** `wait_stream` 通过 event 将副流纳入捕获图，但 task queue 的异步性使得 `AclmdlRICaptureGetInfo` 在 filter callback 中查到的状态是**滞后的**——event 操作还在队列里未下发到设备，副流尚未真正进入 capture。

**补充说明：** `TASK_QUEUE_ENABLE=1` 模式下，所有 stream 的操作共享同一个 device 级别的 task queue（`default_streams[device].repo`），无法做 stream 级别的细粒度 flush，只能以 device 或全局为粒度清空队列。

### 1.3 影响范围

| 条件 | 是否触发 |
|------|---------|
| `TASK_QUEUE_ENABLE=0`（同步下发） | 不触发 |
| `TASK_QUEUE_ENABLE=1` + 单流捕获 | 不触发 |
| `TASK_QUEUE_ENABLE=1` + 多流捕获（fork-join） | **触发** |
| `TASK_QUEUE_ENABLE=2`（已禁止 graph capture） | N/A |

---

## 二、用例分析（以 test_shared_expert_stream_capture_replay 为例）

### 2.1 用例代码骨架

```python
def test_shared_expert_stream_capture_replay(self):
    shared_stream = torch.npu.Stream()
    positions = torch.ones(4, 4, device="npu:0", dtype=torch.bfloat16)

    g = torch.npu.NPUGraph()
    with torch.npu.graph(g):
        stream_default = torch.npu.current_stream()
        out_a = positions + positions                     # ① 主流计算
        shared_stream.wait_stream(stream_default)         # ② fork: 副流等主流
        with torch.npu.stream(shared_stream):
            out_b = positions / positions                 # ③ 副流计算（触发 malloc）
            out_b = out_b + positions                     # ④ 副流继续
        stream_default.wait_stream(shared_stream)         # ⑤ join: 主流等副流

    g.replay()   # 验证结果
```

### 2.2 bug 触发路径

| 步骤 | 操作 | TASK_QUEUE_ENABLE=0 | TASK_QUEUE_ENABLE=1（bug） |
|------|------|---------------------|--------------------------|
| ① | `positions + positions` | 主流 op，正常捕获 | 入队，正常 |
| ② | `shared_stream.wait_stream(default)` | event 立即下发到设备，副流进入 capture | **event 入队到 task queue，未实际执行** |
| ③ | `positions / positions`（副流 malloc） | filter 查到 ACTIVE → 捕获池 | **filter 查到 INACTIVE → 默认池** |
| ④⑤ | 后续计算与 join | 正常 | 数据地址错误，replay 踩内存 |

**关键：步骤②和③之间，task queue 的异步性导致 filter 查到了错误的 capture 状态。**

### 2.3 用例设计意图

- **模拟 MoE shared-expert 模式**：主流做路由计算，副流并行执行 shared expert，最后 join 合并结果
- **两次 replay 验证**：第二次修改输入值为 2.0，验证图可正确复用捕获池内存
- **bfloat16**：贴近实际推理场景的数据类型

---

## 三、方案设计

### 3.1 方案一：filter callback 内 flush task queue

**分支：** `Pynative_fix_task_queue_aclgraph_bug_20260327`

**改动：** 1 个文件，1 行核心改动

```cpp
// NPUGraph.cpp:196-202  capture_begin() 中注册的 filter callback
c10_npu::NPUCachingAllocator::beginAllocateToPool(
    capture_dev_, mempool_id_, [this](aclrtStream stream) {
        aclmdlRICaptureStatus status;
        aclmdlRI model_ri;
+       auto ret = c10_npu::emptyAllNPUStream();  // ← 新增：flush 全部 task queue
        NPU_CHECK_ERROR(c10_npu::acl::AclmdlRICaptureGetInfo(stream, &status, &model_ri));
        return status == ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE && model_ri == model_ri_;
    });
```

**原理：** 在 filter callback 判断 stream capture 状态之前，先调用 `emptyAllNPUStream()` 将所有设备上所有 stream 的 task queue 清空。这保证了 `AclmdlRICaptureGetInfo` 查询时，所有 event 操作（包括 `wait_stream` 下发的 `StreamWaitEvent`）已经实际执行到设备上，capture 状态是准确的。

**调用路径：**
```
malloc() → get_pool() → filter callback(stream)
    → emptyAllNPUStream()         // flush 所有队列
    → AclmdlRICaptureGetInfo()    // 现在状态准确
    → 返回正确的池
```

### 3.2 方案二：NPUEvent::block() 中基于 thread_local 标记触发 flush

**改动：** 3 个文件，28 行

**（1）NPUGraph.h — 新增静态方法声明**

```cpp
struct TORCH_NPU_API NPUGraph {
    // ... existing ...
+   static bool isCaptureUnderway();
+   static void setCaptureUnderway(bool underway);
};
```

**（2）NPUGraph.cpp — thread_local 标记 + 生命周期管理**

```cpp
static thread_local bool t_capture_underway = false;

bool NPUGraph::isCaptureUnderway()
{
    return t_capture_underway;
}

void NPUGraph::setCaptureUnderway(bool underway)
{
    t_capture_underway = underway;
}
```

标记在三个位置维护，覆盖所有生命周期路径：

```cpp
void NPUGraph::capture_begin(...) {
    // ... 原有逻辑 ...
    TORCH_INTERNAL_ASSERT(status == ACL_MODEL_RI_CAPTURE_STATUS_ACTIVE);
+   setCaptureUnderway(true);       // capture 成功启动后才置 true
}

void NPUGraph::capture_end() {
+   setCaptureUnderway(false);      // 第一行清除，确保后续异常不影响状态
    // ... 原有逻辑 ...
}

void NPUGraph::reset() {
    // ... 注释 ...
+   setCaptureUnderway(false);      // 析构/异常清理的最终兜底
    if (has_graph_exec_) { ... }
}
```

**（3）NPUEvent.cpp — block() 中 capture 期间 flush**

```cpp
#include "torch_npu/csrc/core/npu/NPUGraph.h"

void NPUEvent::block(const NPUStream& stream) {
    if (is_created_) {
        // 已有逻辑：PerStreamQueue 模式下等 record 完成
        while ((GetPerStreamQueue() || flags_ == ACL_EVENT_IPC) &&
            !NPUEventManager::GetInstance().IsEventRecorded(event_)) {
            std::this_thread::sleep_for(std::chrono::microseconds(10));
        }
        NPUGuard guard(stream.device_index());
        c10_npu::queue::LaunchWaitEventTask(event_, stream, flags_);
+       // capture 期间：flush task queue，确保 wait_event 下发到设备，
+       // 副流的 capture 状态在后续 malloc 时是准确的
+       if (c10_npu::NPUGraph::isCaptureUnderway()) {
+           c10_npu::emptyAllNPUStream();
+       }
        // ... external event 处理 ...
    }
}
```

**原理：** 在 `NPUEvent::block()`（`stream.wait_stream()` 的底层实现）中，`LaunchWaitEventTask` 将 wait event 入队后，检查 `thread_local` 标记判断是否处于 graph capture 期间，如果是则立即 flush 队列。这确保副流的 capture 状态在后续 malloc 的 filter callback 查询前就已更新。

**调用路径：**
```
stream.wait_stream() → NPUEvent::block()
    → LaunchWaitEventTask()               // wait event 入队
    → NPUGraph::isCaptureUnderway()?      // thread_local 读取，零锁开销
        → emptyAllNPUStream()             // 是 → flush
                                          // 否 → 跳过
```

**设计选择说明：**

flush 放在 `NPUEvent::block()` 而非 `LaunchWaitTask()` 内部，原因是 event 在 CUDA/CANN 模型中天然是 capture 跨流的桥梁（`cudaStreamWaitEvent` 本身就是 capture 感知的），`block()` 中已有类似的事前同步逻辑（PerStreamQueue 的 spin-wait），capture flush 与之属于同一类关注点。

**异常安全分析：**

| 场景 | flag 状态 | 是否泄漏 |
|------|-----------|---------|
| `capture_begin` 内部抛异常 | flag 在末尾才设置，异常在之前 → false | 安全 |
| capture 体内算子抛异常 | Python `__exit__` 保证调 `capture_end` → 置 false | 安全 |
| `capture_end` 自身抛异常 | flag 在第一行已清除 → false | 安全 |
| 手动 `capture_begin` 后异常，未调 `capture_end` | `reset()` / 析构兜底 → 置 false | 安全 |

---

## 四、方案对比

| 维度 | 方案一（filter 内 flush） | 方案二（NPUEvent::block flush） |
|------|--------------------------|-------------------------------|
| **改动量** | 1 文件 / 1 行 | 3 文件 / 28 行 |
| **flush 触发点** | `malloc` → `get_pool` → filter callback | `stream.wait_stream` → `NPUEvent::block` |
| **flush 频率（capture 期间）** | O(N)，N = malloc 次数 | O(M)，M = wait_stream 次数，M << N |
| **非 capture 路径开销** | 无（`captures_underway` 为空时 filter 不被调用） | 无（`thread_local` bool 读取，可忽略） |
| **capture 期间 flush 开销** | **高** — 每次 malloc 都 flush 全部 task queue | **低** — 仅 wait_stream 时 flush |
| **capture 感知机制** | 无额外状态，依赖 allocator 已有的 `captures_underway` | `thread_local` 标记，零锁开销 |
| **正确性保证** | **强** — 每次分配前都确认最新状态 | **依赖假设** — "wait_stream 是 capture 期间唯一改变 stream capture 状态的操作" |
| **模块耦合** | 无新耦合（改动在 callback 内部） | NPUEvent 新增对 NPUGraph 的依赖（include + 静态方法调用） |
| **可维护性** | 高（单点修改） | 中（需维护 flag 生命周期：begin/end/reset 三处） |

---

## 五、测试用例设计

### 5.1 已有测试覆盖

| 用例 | 场景 | 验证点 |
|------|------|--------|
| `test_shared_expert_stream_capture_replay` | 单副流 fork-join（MoE shared-expert 模式） | capture → replay → 改输入 → 再 replay，数值正确 |
| `test_parallel_branch_capture_replay` | 双分支 matmul fork-join + warmup | capture stream 指定、分支合并、多轮 replay 数值 |

### 5.2 建议补充的测试用例

| 用例 | 目的 | 说明 |
|------|------|------|
| **多副流（≥3）fork-join** | 覆盖多 stream 同时进入 capture 的场景 | 3 条副流各做不同计算，join 后聚合 |
| **嵌套 wait_stream** | 副流 A wait 主流，副流 B wait 副流 A | 验证传递性 capture 状态的正确性 |
| **大 tensor 分配** | 触发 large_blocks 池路径 | 使用 >1MB tensor 确保 large pool 也路由正确 |
| **TASK_QUEUE_ENABLE=0 回归** | 确保修改对同步模式无副作用 | 同样用例在 TQ=0 下执行 |
| **capture 期间非关联 stream 的 malloc** | 非 capture stream 的正常分配不被影响 | capture 期间另起 stream 做独立计算 |
| **replay 后 empty_cache + 再 replay** | 验证池内存生命周期管理 | 中间释放缓存，再次 replay 是否正常 |

---

## 六、缺点与风险

### 6.1 方案一

| 风险 | 严重度 | 说明 |
|------|--------|------|
| **capture 期间性能回退** | **高** | `emptyAllNPUStream()` 在每次 malloc 的 filter callback 中调用。capture 期间每个算子可能触发多次 malloc，每次都要 flush 全部 task queue（遍历所有设备所有 stream，调用 `MakeSureQueueEmpty` 等待队列排空）。flush 次数为 O(malloc)，task queue 的异步流水优势在 capture 期间被完全抵消 |
| **返回值未检查** | 低 | `auto ret = c10_npu::emptyAllNPUStream()` 的返回值未检查，失败时静默继续 |

> 注：此前文档中列出的"持有 allocator mutex 时 flush 可能死锁"经分析**不成立**——task queue worker 线程的 dequeue 路径只做 ACL API 调用（`aclrtStreamWaitEvent` 等），不会访问 allocator 的 mutex，不存在环形等待。

### 6.2 方案二

| 风险 | 严重度 | 说明 |
|------|--------|------|
| **假设不完备** | **中** | 依赖 "capture 期间只有 `wait_stream` 能改变 stream 的 capture 状态" 这一假设。如果未来有其他操作也能改变 capture 关联（如新的 ACL API），需要同步添加 flush 点，容易遗漏 |
| **NPUEvent 新增对 NPUGraph 的依赖** | 低 | NPUEvent.cpp 需要 include NPUGraph.h。经验证 include 链无循环依赖，且 NPUEvent 在 CUDA/CANN 模型中本身就是 capture 感知的组件，这种依赖在语义上合理 |
| **flag 生命周期维护** | 低 | 需在 `capture_begin`、`capture_end`、`reset` 三处维护 flag，比方案一的单点修改多两个维护点。但三处清除逻辑简单（均为 `setCaptureUnderway(false)`），且有异常安全覆盖 |

### 6.3 综合评估

| 维度 | 评估 |
|------|------|
| **性能** | 方案二优势明显 — flush 次数从 O(malloc) 降到 O(wait_stream)。capture 虽是一次性操作，但大模型的 graph capture 可能包含大量算子和 malloc，性能差距不可忽视 |
| **正确性** | 方案一更保守，无需假设。方案二的假设在当前 CUDA/CANN 模型下成立（`StreamWaitEvent` 是唯一的跨流 capture 传播机制），但需关注未来 ACL API 扩展 |
| **可维护性** | 方案一改动更少更集中。方案二涉及 3 个文件但各自逻辑清晰，flag 生命周期有完整的异常安全覆盖 |
| **架构合理性** | 方案一将问题修在 allocator 的 callback 内，是"对症"；方案二修在 event 层，event 是 capture 跨流的桥梁，更接近"对因"，但本质上两者都在补偿 task queue 异步性带来的状态滞后 |
