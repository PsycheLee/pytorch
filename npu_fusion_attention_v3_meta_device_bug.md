# npu_fusion_attention_v3 的 seed/offset meta device 问题定位与修复

## 1. 背景

### 1.1 业务场景

在华为 NPU 上使用 `torch.compile` + aclgraph（类似 CUDA 的 cudagraph）加速大模型推理时，`npu::npu_fusion_attention_v3` 是核心的 Flash Attention 算子。该算子通过 `torch.library.register_fake` 注册了形状推断函数，以支持 `torch.compile` 的 tracing 阶段。

### 1.2 算子注册现状

```python
# torch_npu/.../op_plugin/python/meta/_fake_registrations.py

@torch.library.register_fake("npu::npu_fusion_attention_v3")
def npu_fusion_attention_forward_v3(query, key, value, head_num, input_layout, ...):
    # ... 根据 input_layout 计算输出 shape ...

    seed = torch.empty([1], dtype=torch.long, device='meta')       # ← 问题所在
    offset = torch.empty([1], dtype=torch.long, device='meta')     # ← 问题所在
    attention_score = query.new_empty(aten_score_shape, dtype=query.dtype, device=query.device)
    softmax_max = torch.empty(softmax_shape, dtype=torch.float32, device=query.device)
    softmax_sum = torch.empty(softmax_shape, dtype=torch.float32, device=query.device)
    softmax_out = torch.empty([0], dtype=query.dtype, device=query.device)
    return (attention_score, softmax_max, softmax_sum, softmax_out, seed, offset)
```

开发者参考了 PyTorch 原生 SDPA 的 meta 注册实现（`torch/_meta_registrations.py:5936`），将 seed/offset 的 device 设置为 `'meta'`。PyTorch 原生代码中有如下注释：

```python
# Note [Seed and Offset]: device for seed and offset below depends on whether we are
# capturing or not, but at the time of tracing we don't know if we are going to use
# cudagraphs or not, so we return meta tensors here
```

看起来用 `device='meta'` 是合理的，**但这个做法只适用于 `@register_meta`，不适用于 `@torch.library.register_fake`**。

### 1.3 发现问题

在启用 aclgraph 后，发现 graph 被意外切分成多个 segment，导致性能不达预期。通过 inductor 日志定位到 `should_partition` 阶段，seed/offset 对应的节点被判定为 "non gpu ops" 触发了 partition。

---

## 2. 问题根因

### 2.1 核心原因：`register_meta` 和 `register_fake` 走了完全不同的 FakeTensorMode 分发路径

在 `FakeTensorMode._dispatch_impl`（`torch/_subclasses/fake_tensor.py:2286`）中存在两条路径：

**路径 A — `register_meta`（PyTorch 原生 aten 算子）**：
```python
# fake_tensor.py:2754-2766
with in_kernel_invocation_manager(self):     # 关闭 FakeTensorMode
    r = func(*args, **kwargs)                 # meta kernel 产出纯 meta tensor
return wrap_meta_outputs_with_default_device_logic(r, ...)  # ★ 自动将 meta → cuda/npu
```

**路径 B — `register_fake`（自定义算子，如 NPU）**：
```python
# fake_tensor.py:2689-2697
maybe_fake_impl = simple_registry.singleton.find(func.name()).fake_impl.kernel
if maybe_fake_impl:
    with set_ctx_getter(...), self:           # FakeTensorMode 保持激活
        result = maybe_fake_impl(*args, **kwargs)  # 直接执行用户函数
        return maybe_propagate_real_tensors(result) # ★ 没有 device 转换，直接返回
```

两条路径的关键差异：

| | 路径 A（register_meta） | 路径 B（register_fake） |
|---|---|---|
| FakeTensorMode 状态 | **关闭**（`in_kernel_invocation_manager`） | **保持激活** |
| kernel 内 `torch.empty(device='meta')` | 产出**纯 meta tensor** | 被 FakeTensorMode 拦截，产出 **FakeTensor(device=meta)** |
| 输出后处理 | `wrap_meta_outputs_with_default_device_logic` 将 meta → common_device | **无后处理** |

### 2.2 详细分析

#### 路径 A 的自动转换机制

当 PyTorch 原生 SDPA 通过 `@register_meta` 注册时：

1. `in_kernel_invocation_manager`（`fake_tensor.py:525`）调用 `_DisableTorchDispatch()`，完全关闭 FakeTensorMode
2. meta kernel 中 `torch.empty((), device="meta")` 创建**纯 meta tensor**（不是 FakeTensor）
3. 返回后，`wrap_meta_outputs_with_default_device_logic`（`fake_tensor.py:2844`）遍历所有输出：
   - 调用 `_find_common_device(func, flat_args)`（`fake_tensor.py:875`）从输入 FakeTensor 推导出 `common_device=cuda:0`
   - 对每个非 FakeTensor 的 meta 输出，调用 `from_meta_and_device(seed, cuda:0)`（`fake_tensor.py:491`）
   - 将纯 meta tensor 包装为 `FakeTensor(device=cuda:0)`

**所以原生 SDPA 的 seed/offset 虽然在 meta kernel 中用了 `device="meta"`，但最终到 inductor 手里时已经是 `device=cuda:0` 的 FakeTensor 了。**

#### 路径 B 缺少自动转换

当 NPU 算子通过 `@torch.library.register_fake` 注册时：

1. `with self:`（`fake_tensor.py:2695`）让 FakeTensorMode 保持激活
2. fake impl 中 `query` 是 `FakeTensor(device=npu:X)`，`query.device` 返回 `npu:X`
3. `torch.empty([1], device='meta')` 被 FakeTensorMode 拦截，创建 `FakeTensor(device=meta)`
4. 返回后**直接返回** result（第 2697 行），**没有** `wrap_meta_outputs_with_default_device_logic`

**所以 NPU 算子的 seed/offset 到 inductor 手里时仍然是 `device=meta` 的 FakeTensor。**

### 2.3 问题传导链

```
register_fake 中 seed = torch.empty([1], device='meta')
  ↓
FakeTensorMode 拦截 → FakeTensor(device=meta)
  ↓ 无后处理，直接返回
FallbackKernel.create → process_kernel 重新执行，seed 仍为 FakeTensor(device=meta)
  ↓
tensor_to_layout(seed) → FixedLayout(device=meta)          # ir.py:7805
  ↓
MultiOutput 节点 device=meta                                # ir.py:7882
  ↓
ExternKernelSchedulerNode.get_device() → meta               # scheduler.py:462
  ↓
should_partition → is_gpu() → False → return True           # scheduler.py:4694
  ↓
aclgraph 在此处被切断，性能下降
```

---

## 3. 问题影响

### 3.1 aclgraph partition 被切断（严重）

`should_partition`（`scheduler.py:4649`）中：

```python
if not node.is_gpu():                    # scheduler.py:4694
    log_partition_reason("non gpu ops", node=node)
    return True                          # 触发 partition
```

seed/offset 的 MultiOutput 节点 `device=meta` → `is_gpu()` 返回 False → 触发 partition。

本来应该是一整个 aclgraph 的计算图被切成多段：

```
┌─────────────────────────────────────────────────┐
│ 期望：整个 forward 是一个 aclgraph segment        │
│ [matmul] → [attention] → [layernorm] → [mlp]   │
└─────────────────────────────────────────────────┘

实际：被 seed/offset 切断
┌──────────────┐   partition   ┌───────────────────┐
│ segment 1    │ ←──────────→ │ segment 2          │
│ [matmul]→    │  seed/offset  │ →[layernorm]→[mlp]│
│ [attention]  │  (meta device)│                    │
└──────────────┘               └───────────────────┘
```

每次 partition 意味着一次 aclgraph 的 replay 和重新 capture，引入额外开销。

### 3.2 codegen flush 行为异常（轻微）

```python
# scheduler.py:5454-5458
if device is not None and device.type != "meta" and self.get_backend(device).ready_to_flush():
```

`device=meta` 的节点不会触发 flush。实际影响较小，因为后续 GPU 节点会补偿。

### 3.3 运行时正确性不受影响

FallbackKernel 的 codegen 直接调用实际的 NPU C++ kernel：

```python
# 生成的代码：
buf0, buf1, buf2, buf3, buf4, buf5 = torch.ops.npu.npu_fusion_attention_v3(query, key, value, ...)
```

实际 kernel 返回的 seed/offset 是真实的 NPU tensor，tracing 阶段的 device 标记不影响运行时行为。

---

## 4. 对比 PyTorch 原生 SDPA 的 C++ 实现

PyTorch 原生 SDPA 在 C++ 层面，seed/offset 的 device 是**运行时动态决定**的：

```cpp
// aten/src/ATen/native/transformers/cuda/attention.cu:1287-1322

// Note [Seed and Offset Device]
const bool in_capture_stream =
    at::cuda::currentStreamCaptureStatus() != at::cuda::CaptureStatus::None;
auto device = in_capture_stream ? at::kCUDA : at::kCPU;

if (use_dropout) {
    if (in_capture_stream) {
        // cudagraph capture 模式：seed/offset 必须在 CUDA 上
        seed_t = at::empty({}, at::dtype(at::kLong).device(at::kCUDA));
    } else {
        // 非 capture 模式：seed/offset 放在 CPU 上（只是标量值）
        seed_t = at::scalar_tensor(static_cast<int64_t>(seed), at::dtype(at::kLong));
        // 默认 CPU
    }
}
```

这就是为什么 meta kernel 用 `device="meta"` — tracing 时无法确定运行时是否使用 cudagraph。但通过路径 A 的 `wrap_meta_outputs_with_default_device_logic`，这些 meta tensor 在 tracing 阶段被统一转换为 `cuda:0`，不影响 inductor 的调度决策。

---

## 5. 解决方案

### 5.1 修复代码

```python
@torch.library.register_fake("npu::npu_fusion_attention_v3")
def npu_fusion_attention_forward_v3(query, key, value, head_num, input_layout, ...):
    # ... shape 计算逻辑不变 ...

    # 修复：使用 query.device 而非 'meta'
    seed = torch.empty([1], dtype=torch.long, device=query.device)
    offset = torch.empty([1], dtype=torch.long, device=query.device)

    attention_score = query.new_empty(aten_score_shape, dtype=query.dtype, device=query.device)
    softmax_max = torch.empty(softmax_shape, dtype=torch.float32, device=query.device)
    softmax_sum = torch.empty(softmax_shape, dtype=torch.float32, device=query.device)
    softmax_out = torch.empty([0], dtype=query.dtype, device=query.device)
    return (attention_score, softmax_max, softmax_sum, softmax_out, seed, offset)
```

### 5.2 为什么 `query.device` 在 `register_fake` 中是安全的

在路径 B（`register_fake`）中，FakeTensorMode 保持激活：
- `query` 是 `FakeTensor(device=npu:X)`
- `query.device` 返回 `npu:X`（FakeTensor 的 fake device，不是底层 meta device）
- `torch.empty([1], device=query.device)` 被 FakeTensorMode 拦截，创建 `FakeTensor(device=npu:X)`

这保证了 seed/offset 在 tracing 阶段被正确标记为 NPU device。

对比路径 A（`register_meta`）中：
- FakeTensorMode 被关闭，`query` 暴露的是底层 meta tensor
- `query.device` 返回 `meta`
- 所以 PyTorch 原生代码中 `res = torch.empty(..., device=query.device)` 也会产出 meta tensor
- 但有 `wrap_meta_outputs_with_default_device_logic` 兜底

**两种路径下 `device=query.device` 都是正确的做法**：
- 路径 A：产出 meta tensor → 后处理自动转为 cuda
- 路径 B：直接产出 npu FakeTensor → 无需后处理

### 5.3 修复后的效果

```
修复前：
seed/offset → FakeTensor(device=meta)
  → is_gpu() = False → should_partition = True → aclgraph 被切断

修复后：
seed/offset → FakeTensor(device=npu:X)
  → is_gpu() = True → should_partition = False → aclgraph 完整捕获
```

### 5.4 排查类似问题的方法

对于所有通过 `@torch.library.register_fake` 注册的 NPU 算子，检查是否有 `device='meta'` 或 `device='cpu'` 的输出 tensor。所有输出 tensor 都应该使用输入 tensor 的 device：

```python
# 错误模式
torch.empty(..., device='meta')
torch.empty(..., device='cpu')

# 正确模式
torch.empty(..., device=query.device)
input_tensor.new_empty(...)
```

---

## 6. 经验总结

### 6.1 不要照搬 PyTorch 原生的 `device='meta'` 模式

PyTorch 原生在 `@register_meta` 中使用 `device='meta'` 是有 `wrap_meta_outputs_with_default_device_logic` 保驾护航的。`@torch.library.register_fake` 没有这个机制，必须由开发者自己保证输出 tensor 的 device 正确。

### 6.2 两种注册方式的心智模型

| | `@register_meta` | `@torch.library.register_fake` |
|---|---|---|
| 你在操作什么 | 底层 meta tensor（无 device 概念） | FakeTensor（有明确的 fake device） |
| device 由谁负责 | 框架自动转换 | **开发者自己负责** |
| `query.device` 返回 | `meta` | `npu:X`（真实 device） |
| `torch.empty(device='meta')` | 产出纯 meta tensor（后续自动转换） | 产出 FakeTensor(device=meta)（不会被转换） |

### 6.3 调试方法

当 aclgraph/cudagraph 出现意外 partition 时，开启 inductor 日志查看 partition 原因：

```python
import logging
torch._logging.set_logs(inductor=logging.DEBUG)
```

在日志中搜索 `"non gpu ops"` 即可定位到哪些节点的 device 不正确。然后反查对应算子的 `register_fake` 实现中的 device 设置。
