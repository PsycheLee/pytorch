# ACLGraph 多流捕获开发指南

## 背景：为什么多流需要特殊处理

单流捕获时，所有 op 都在 `capture_stream` 上，捕获状态天然一致。多流场景下，secondary stream 默认处于"游离"状态——allocator 不知道它属于哪个 capture，会把内存分配到默认池，导致 replay 时内存无效而崩溃。

**核心原则：secondary stream 必须通过 `wait_stream` 显式加入捕获上下文。**

---

## 一、流进入捕获状态的机制

```
                                  fork                              join
capture_stream  ──[BeginCapture]──►──────────────────────────[wait_stream]──►──[EndCapture]──
                                   │                              ▲
                                   ▼                              │
side_stream     ────────────────[wait_stream]──[捕获状态 ACTIVE]──►► 退出捕获状态
                                   ↑
                                加入捕获状态
```


`side_stream.wait_stream(capture_stream)` 做了两件事：

1. **CPU 侧**：立即更新 side_stream 的捕获状态为 ACTIVE（allocator 据此将内存分配到私有池）
2. **硬件侧**：向 side_stream 的命令队列提交一个等待任务（等 capture_stream 到达该点）

> **注意（TASK_QUEUE=1）**：当 `TASK_QUEUE=1` 时，CPU 侧调用返回后操作可能还在异步任务队列中未下发，导致 `AclmdlRICaptureGetInfo` 查到的状态仍是 NONE。解决方法见第五节。

---

## 二、标准代码模板

### 模板 1：串行链（capture → side → capture）

最常见模式，side_stream 做一段工作后结果交还 capture_stream。

```python
import torch
import torch_npu

DEVICE = "npu:0"
DTYPE  = torch.float16

capture_stream = torch.npu.Stream()
side_stream    = torch.npu.Stream()
g = torch.npu.NPUGraph()

# ── 预热（必须与 capture 路径结构完全一致）─────────────────────────
capture_stream.wait_stream(torch.npu.current_stream())
with torch.npu.stream(capture_stream):
    for _ in range(3):
        side_stream.wait_stream(capture_stream)   # 预热也要走相同的流切换路径
        with torch.npu.stream(side_stream):
            _ = side_op(static_input)
        capture_stream.wait_stream(side_stream)
        _ = main_op(static_input)
torch.npu.current_stream().wait_stream(capture_stream)
torch.npu.synchronize()

# ── 捕获 ─────────────────────────────────────────────────────────────
with torch.npu.stream(capture_stream):            # ① 必须在 capture_stream 上下文内
    with torch.npu.graph(g, stream=capture_stream):

        result_a = main_op_1(static_input)

        # ② 关键：在 graph 上下文内部调用 wait_stream，side_stream 加入捕获
        side_stream.wait_stream(capture_stream)

        with torch.npu.stream(side_stream):
            result_b = side_op(result_a)          # 此时 side_stream 处于捕获状态

        # ③ capture_stream 等 side_stream 完成，汇合结果
        capture_stream.wait_stream(side_stream)

        output = main_op_2(result_b)

# ── 回放 ─────────────────────────────────────────────────────────────
g.replay()
torch.npu.synchronize()
```

**wait_stream 调用位置规则：**

| 调用 | 必须在哪里 | 作用 |
|------|-----------|------|
| `side_stream.wait_stream(capture_stream)` | `with torch.npu.graph(...)` **内部** | side_stream 加入捕获 |
| `capture_stream.wait_stream(side_stream)` | `with torch.npu.graph(...)` **内部** | 结果同步回主流 |

---

### 模板 2：并行分支（两流同时计算，最后 merge）

```python
with torch.npu.stream(capture_stream):
    with torch.npu.graph(g, stream=capture_stream):

        # side_stream 先等 capture_stream（保证共享输入数据已就绪），然后分叉
        side_stream.wait_stream(capture_stream)    # 分叉点，side_stream 加入捕获

        # 两流并行执行
        with torch.npu.stream(side_stream):
            branch_b = op_b(shared_input)          # side_stream 并行计算

        branch_a = op_a(shared_input)              # capture_stream 并行计算

        # merge：capture_stream 等 side_stream 完成
        capture_stream.wait_stream(side_stream)

        output = branch_a + branch_b
```

---

### 模板 3：模拟 Dropout（side_stream 生成 mask，capture_stream 使用）

```python
with torch.npu.stream(capture_stream):
    with torch.npu.graph(g, stream=capture_stream):

        # 1. side_stream 同步到 capture_stream 当前进度，加入捕获
        side_stream.wait_stream(capture_stream)

        # 2. side_stream 生成 mask（对应 aclnnDropoutGenMaskV2）
        with torch.npu.stream(side_stream):
            mask = gen_mask_op(static_input)

        # 3. capture_stream 等待 mask 生成完成
        capture_stream.wait_stream(side_stream)

        # 4. 使用 mask（对应 aclnnDropoutDoMask）
        output = static_input * mask
```

---

## 三、完整可运行示例

```python
"""
两条流 ACLGraph 捕获示例（含预热 + 捕获 + 回放 + 换数据验证）
"""
import torch
import torch_npu

DEVICE = "npu:0"
DTYPE  = torch.float16
M, K   = 64, 64


def example_chain():
    """串行链：capture_stream → side_stream → capture_stream"""
    x  = torch.randn(M, K, dtype=DTYPE, device=DEVICE)
    w1 = torch.randn(K, K, dtype=DTYPE, device=DEVICE)
    w2 = torch.randn(K, K, dtype=DTYPE, device=DEVICE)
    w3 = torch.randn(K, K, dtype=DTYPE, device=DEVICE)

    # Eager 参考值
    ref = torch.relu(x @ w1) @ w2 @ w3

    # 静态 buffer（capture 期间地址必须固定）
    sx = x.clone()

    capture_stream = torch.npu.Stream()
    side_stream    = torch.npu.Stream()
    g = torch.npu.NPUGraph()

    # 预热
    capture_stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(capture_stream):
        for _ in range(3):
            side_stream.wait_stream(capture_stream)
            with torch.npu.stream(side_stream):
                _h2 = torch.relu(torch.matmul(sx, w1)) @ w2
            capture_stream.wait_stream(side_stream)
            _ = _h2 @ w3
    torch.npu.current_stream().wait_stream(capture_stream)
    torch.npu.synchronize()

    # 捕获
    with torch.npu.stream(capture_stream):
        with torch.npu.graph(g, stream=capture_stream):
            h1 = torch.relu(torch.matmul(sx, w1))
            side_stream.wait_stream(capture_stream)   # ← 加入捕获
            with torch.npu.stream(side_stream):
                h2 = h1 @ w2
            capture_stream.wait_stream(side_stream)   # ← 汇合
            output = h2 @ w3

    # 回放
    g.replay()
    torch.npu.synchronize()
    print(f"误差: {(output - ref).abs().max().item():.4e}")

    # 换数据再回放
    x2 = torch.randn(M, K, dtype=DTYPE, device=DEVICE)
    sx.copy_(x2)
    ref2 = torch.relu(x2 @ w1) @ w2 @ w3
    g.replay()
    torch.npu.synchronize()
    print(f"换数据误差: {(output - ref2).abs().max().item():.4e}")


if __name__ == "__main__":
    torch.npu.set_device(DEVICE)
    example_chain()
```

---

## 四、常见错误模式

### ❌ 错误 1：wait_stream 在 graph 上下文外

```python
# 错误：此时还没开始捕获，wait_stream 不会让 side_stream 加入捕获状态
side_stream.wait_stream(capture_stream)

with torch.npu.graph(g, stream=capture_stream):
    with torch.npu.stream(side_stream):
        result = side_op(x)    # side_stream 没有在捕获状态，内存分配进默认池！
```

```python
# 正确：wait_stream 必须在 graph 上下文内部
with torch.npu.graph(g, stream=capture_stream):
    side_stream.wait_stream(capture_stream)    # ← 在内部
    with torch.npu.stream(side_stream):
        result = side_op(x)
```

---

### ❌ 错误 2：遗漏 capture_stream.wait_stream(side_stream)

```python
with torch.npu.graph(g, stream=capture_stream):
    side_stream.wait_stream(capture_stream)
    with torch.npu.stream(side_stream):
        result = side_op(x)
    # 缺少同步！
    output = use(result)    # 数据竞争：result 可能还没写完
```

```python
# 正确：使用 side_stream 的结果前，必须等 side_stream 完成
with torch.npu.graph(g, stream=capture_stream):
    side_stream.wait_stream(capture_stream)
    with torch.npu.stream(side_stream):
        result = side_op(x)
    capture_stream.wait_stream(side_stream)    # ← 不可缺少
    output = use(result)
```

---

### ❌ 错误 3：预热时流结构与 capture 不一致

```python
# 错误预热：只跑了 capture_stream 上的 op，没有 side_stream 参与
with torch.npu.stream(capture_stream):
    for _ in range(3):
        _ = main_op(x)

# 正确预热：流切换结构必须与 capture 完全一致
with torch.npu.stream(capture_stream):
    for _ in range(3):
        side_stream.wait_stream(capture_stream)
        with torch.npu.stream(side_stream):
            _ = side_op(x)
        capture_stream.wait_stream(side_stream)
        _ = main_op(x)
```

---

### ❌ 错误 4：replay 之间调用 empty_cache（expandable_segments=True 时）

```python
# 错误：开启 expandable_segments 时，empty_cache 会释放图依赖的物理内存
for i in range(N):
    g.replay()
    torch.npu.empty_cache()    # ← 危险！可能导致下次 replay 崩溃

# 正确：replay 之间不调用 empty_cache
for i in range(N):
    g.replay()
torch.npu.synchronize()
# 在所有 replay 结束后，若需要释放则在此处调用
```

---

## 五、TASK_QUEUE=1 场景的特殊处理

### 问题原因

当 `TASK_QUEUE=1` 时，CPU 侧 API 调用会将操作异步放入任务队列，调用立即返回但操作尚未真正提交给运行时。这导致如下时序问题：

```
CPU 调用 side_stream.wait_stream(capture_stream)
  → 操作进入 task_queue（异步排队中）
  → CPU 立即返回

CPU 调用内存分配（下一行 op 触发）
  → allocator.get_pool() 调用 AclmdlRICaptureGetInfo(side_stream)
  → 此时 wait_stream 任务还在队列中，尚未执行
  → 查询结果是 NONE  ← 时序错误
  → 内存分配进默认池  ← 导致 replay 崩溃的根本原因
```

### 解决方法

在 capture 开始前，通过同步操作强制 flush task_queue：

```python
# 方法：capture 前先同步，确保 task_queue 清空
torch.npu.synchronize()                           # flush task_queue

with torch.npu.stream(capture_stream):
    with torch.npu.graph(g, stream=capture_stream):
        side_stream.wait_stream(capture_stream)   # 此时可以立即生效
        ...
```

---

## 六、完整检查清单

```
捕获前准备：
  ☑ TASK_QUEUE=1 时，capture 前调用 torch.npu.synchronize() flush 任务队列
  ☑ 预热路径与 capture 路径完全一致（含所有 wait_stream 调用）
  ☑ 预热完成后调用 torch.npu.synchronize()

捕获期间：
  ☑ with torch.npu.graph(g, stream=capture_stream) 在最外层
  ☑ side_stream.wait_stream(capture_stream) 在 graph 上下文内、切流前
  ☑ with torch.npu.stream(side_stream) 包裹 side_stream 上的所有 op
  ☑ capture_stream.wait_stream(side_stream) 在使用 side_stream 结果前

静态 buffer：
  ☑ 所有输入输出使用 .clone() 出来的静态 tensor
  ☑ 换数据时用 static_tensor.copy_(new_data)，不重新赋值变量

回放期间：
  ☑ replay 之间不调用 empty_cache()（expandable_segments=True 时尤其危险）
  ☑ 每次 replay 前将新数据 copy 到静态 buffer
```
