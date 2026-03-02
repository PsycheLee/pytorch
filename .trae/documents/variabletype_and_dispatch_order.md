# VariableType 与 Dispatch 顺序解析

## 一、VariableType 是做什么的？

**VariableType** 是 autograd 的 C++ 层，负责为每个算子调用注入梯度相关逻辑。

根据 `gen_variable_type.py` 的注释：

> VariableType is a subclass of at::Type that provides the binding code necessary to provide a differentiable version of ATen operators.
>
> - 给定一个不可微的 forward 实现，关联一个 backward 实现使其可微（常见情况）
> - 某些函数不需要 backward 实现
> - 某些函数通过组合其他 ATen 函数实现，直接 dispatch 到 Type 超类，由其子成分再回到 VariableType

它主要做三件事：

1. **Backward**：根据 `derivatives.yaml` 保存输入、构建 grad_fn、实现反向传播
2. **Forward AD（JVP）**：根据 `result:` 公式（或 fallback 到 JIT 分解）计算切向量
3. **Redispatch**：完成 autograd 包装后，再次 dispatch 到底层 backend 做实际数值计算

VariableType 的 kernel 注册在 **Autograd 系列 dispatch key** 上（`AutogradCPU`, `AutogradCUDA`, `AutogradPrivateUse1` 等）：

```cpp
// torch/csrc/autograd/VariableTypeManual.cpp
TORCH_LIBRARY_IMPL(aten, Autograd, m) {
    // 手动注册的 VariableType kernel
}
```

---

## 二、为什么「没有命中 CompositeImplicitAutograd 就会走到 VariableType」？

这里有个容易混淆的点：**VariableType 并不是「没命中 CompositeImplicitAutograd 才走到」的，而是本来就会走到**。

### 1. 两个不同层级的 Dispatch

PyTorch 的 dispatch 分两层：

| 层级 | Dispatch Key | 职责 |
|------|--------------|------|
| **Autograd 层** | AutogradCPU, AutogradCUDA, AutogradPrivateUse1... | VariableType：处理 backward、forward AD 逻辑 |
| **Backend 层** | CPU, CUDA, PrivateUse1... | 实际数值计算（或 CompositeImplicitAutograd 分解） |

调用流程是：

```
算子调用（如 matmul）
    ↓
① 先经过 Autograd 层（VariableType）
   - 处理 backward / forward AD
   - 需要 primal 时 redispatch 到 backend
    ↓
② 再进入 Backend 层
   - 这里才决定：用 backend kernel 还是 CompositeImplicitAutograd 分解
```

所以：**VariableType 永远会先执行**，和是否命中 CompositeImplicitAutograd 无关。

### 2. CompositeImplicitAutograd 在哪一层？

CompositeImplicitAutograd 是 **alias dispatch key**，映射到 backend keys（math_dispatch_keyset）：

```cpp
// c10/core/DispatchKeySet.cpp
case DispatchKey::CompositeImplicitAutograd:
  return math_dispatch_keyset;
```

也就是说，**CompositeImplicitAutograd 的分解是作为 backend 层的实现**，发生在 VariableType 之后的 redispatch 阶段。

### 3. 真正的问题所在

- **CUDA 上**：matmul 没有单独的 CUDA kernel，backend 层走 CompositeImplicitAutograd 分解（mm/bmm 等）
- **NPU 上**：matmul 在 PrivateUse1 上注册了自己的 kernel，backend 层直接走 NPU matmul，**绕过了 CompositeImplicitAutograd 分解**

所以更准确的说法是：

- VariableType **一定会执行**
- 区别在于 **backend 层有没有用 CompositeImplicitAutograd 分解**
- CUDA：backend 用分解 → 分解出的 mm/bmm 有 `result:` 公式 → forward AD 在它们的 VariableType 里完成
- NPU：backend 不用分解 → matmul 整体在 VariableType 里需要 tangent，但既无 `result:` 也无 JIT 分解 → 报错

---

## 三、总结表

| 问题 | 答案 |
|------|------|
| VariableType 是做什么的？ | autograd 的 C++ 包装层：处理 backward、forward AD，再 redispatch 到 backend 做实际计算 |
| 为什么会「走到」VariableType？ | 只要张量参与 autograd，VariableType 一定会经过，不是「没命中别的才走到」 |
| 真正受影响的是什么？ | **backend 层是否用 CompositeImplicitAutograd 分解**。CUDA 用了，NPU 没用（被 PrivateUse1 覆盖），所以 NPU 上 matmul 的 forward AD 会失败 |
