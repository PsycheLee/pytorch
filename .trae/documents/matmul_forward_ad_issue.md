# NPU 后端 matmul 前向 AD 不可用问题分析

## 问题现象

在 CUDA 上执行 `torch.matmul` 的前向微分（Forward AD）可以正常工作，但在 NPU 上会报错找不到 matmul 的 forward AD 实现。

## 根本原因

torch_npu 在 `PrivateUse1` dispatch key 上注册了自己的 `matmul` 实现，覆盖了 PyTorch 上游的 `CompositeImplicitAutograd` 分解行为。而 `matmul` 自身没有 JVP（Jacobian-Vector Product）公式，导致 forward AD 失败。

---

## PyTorch Forward AD 机制

### JVP 公式

Forward AD 依赖 `derivatives.yaml` 中的 `result:` 字段定义 JVP 公式：

```yaml
# pytorch-main/tools/autograd/derivatives.yaml

# mm 有 JVP 公式 (L1204-L1207)
- name: mm(Tensor self, Tensor mat2) -> Tensor
  self: mm_mat1_backward(...)
  mat2: mm_mat2_backward(...)
  result: at::mm(self_t, mat2_p) + at::mm(self_p, mat2_t)   # ← JVP 公式

# bmm 有 JVP 公式 (L378-L381)
- name: bmm(Tensor self, Tensor mat2) -> Tensor
  self: grad.bmm(mat2.transpose(1, 2).conj())
  mat2: self.transpose(1, 2).conj().bmm(grad)
  result: self_t.bmm(mat2_p) + self_p.bmm(mat2_t)           # ← JVP 公式

# matmul 没有 JVP 公式 (L383-L384)
- name: matmul(Tensor self, Tensor other) -> Tensor
  self, other: matmul_backward(grad, self, other, grad_input_mask)
  # ← 没有 result: 字段，无 JVP 公式！
```

### CompositeImplicitAutograd 与 Forward AD 的关系

`CompositeImplicitAutograd` 算子对 forward AD 是透明的：算子分解为子算子，子算子各自处理 forward AD。因此即使 `matmul` 自身没有 JVP 公式，只要它分解为有 JVP 公式的 `mm`/`bmm`，forward AD 就能正常工作。

---

## Dispatch 差异对比

### CUDA 上的 dispatch 链路（正常工作）

CUDA 没有为 `matmul` 注册专门的 kernel，使用 PyTorch 上游的 CompositeImplicitAutograd 分解：

```
torch.matmul(a_cuda, b_cuda)  [输入有 tangent]
  │
  ├─ 检查 AutogradCUDA → 无 matmul 特定 kernel
  ├─ 走 CompositeImplicitAutograd 分解
  │   └─ pytorch-main/torch/_decomp/decompositions.py L4662-L4681
  │       2D×2D → torch.mm(tensor1, tensor2)
  │       3D×3D → torch.bmm(...)
  │
  ├─ mm 被调用
  │   ├─ Autograd key 上 mm 的 autograd 公式生效
  │   ├─ mm 有 JVP 公式: at::mm(self_t, mat2_p) + at::mm(self_p, mat2_t)
  │   └─ forward AD 成功 ✅
```

### NPU 上的 dispatch 链路（报错）

torch_npu 的 op_plugin 在 `PrivateUse1` 上注册了 matmul kernel，覆盖了分解：

```
torch.matmul(a_npu, b_npu)  [输入有 tangent]
  │
  ├─ 检查 Autograd 别名 key → matmul 有 autograd 公式 (derivatives.yaml)
  │   ├─ 检查 matmul 是否有 JVP 公式
  │   └─ matmul 没有 result: 字段 → 无 JVP 公式
  │
  └─ forward AD 报错 ❌
      "matmul does not have a forward-mode AD formula"
```

**注意**：由于 `PrivateUse1` 上有 matmul kernel，`CompositeImplicitAutograd` 的分解被跳过，`matmul` 作为一个不可分解的原子算子处理，而它自身没有 JVP 公式。

---

## 涉及的关键代码

### 1. matmul 的 CompositeImplicitAutograd 分解（PyTorch 上游）

```python
# pytorch-main/torch/_decomp/decompositions.py L4662
@aten.matmul.default.py_impl(DispatchKey.CompositeImplicitAutograd)
def matmul(tensor1, tensor2, *, is_out=False):
    if dim_tensor1 == 2 and dim_tensor2 == 2:
        return torch.mm(tensor1, tensor2)
    # ... 其他维度组合分解为 bmm/mv/dot 等
```

### 2. torch_npu 覆写 matmul（op_plugin 注册）

```yaml
# third_party/op-plugin/op_plugin/config/op_plugin_functions.yaml L3255
- func: matmul(Tensor self, Tensor other) -> Tensor
  acl_op: all_version
  op_api: [v2.1, newest]
```

注册到 `PrivateUse1` dispatch key 上，覆盖 CompositeImplicitAutograd。

### 3. matmul 在 OVERWRITE_API_LIST 中

```python
# torchnpugen/utils.py L260-L265
OVERWRITE_API_LIST = [
    'matmul',
    'matmul.out',
    'matmul_backward',
    'matmul_double_backward',
]
```

### 4. 条件注册机制

```python
# torchnpugen/utils.py L569-L572
# 生成的 C++ 代码在 import torch_npu 时执行
if f"{f.func.name}" in OVERWRITE_API_LIST:
    return f"""if (std::getenv("TORCH_NPU_USE_COMPATIBLE_IMPL") == nullptr ||
    std::string(std::getenv("TORCH_NPU_USE_COMPATIBLE_IMPL")) != "1") {{
    m.impl("{f.func.name}", {payload});
}}"""
```

### 5. Autograd fallback（兜底机制）

```cpp
// torch_npu/csrc/aten/VariableFallbackKernel.cpp L233
TORCH_LIBRARY_IMPL(_, AutogradPrivateUse1, m) {
    m.fallback(torch::CppFunction::makeFromBoxedFunction<
        &npuBasicAutogradNotImplementedFallbackImpl>());
}
```

### 6. NPU Tensor 的 DispatchKeySet

```cpp
// torch_npu/csrc/core/NPUTensorImpl.cpp L14
c10::DispatchKeySet{
    c10::DispatchKey::PrivateUse1,
    c10::DispatchKey::AutogradPrivateUse1
}
```

---

## 对比总结

| 维度 | CUDA | NPU |
|------|------|-----|
| matmul 实现来源 | CompositeImplicitAutograd（分解为 mm/bmm） | op_plugin 的 PrivateUse1 kernel（不分解） |
| Forward AD 实际处理的算子 | `mm` / `bmm`（有 JVP 公式） | `matmul` 自身（无 JVP 公式） |
| Forward AD 结果 | 成功 | 失败 |

---

## 临时解决方案

设置环境变量禁用 matmul 的覆写注册，回退到 CompositeImplicitAutograd 分解：

```bash
# 在 import torch_npu 之前设置
export TORCH_NPU_USE_COMPATIBLE_IMPL=1
python your_script.py
```

或在 Python 代码中：

```python
import os
os.environ["TORCH_NPU_USE_COMPATIBLE_IMPL"] = "1"

import torch
import torch_npu  # 此时读取环境变量，跳过 matmul 覆写
```

**注意**：该环境变量在 `import torch_npu` 时由 `std::getenv` 读取（运行时，非编译时），库加载完成后再修改无效。

---

## 可能的正式修复方向

1. **为 matmul 添加 JVP 公式**：在 torch_npu 的 derivatives 中添加 `result:` 字段
2. **让 NPU matmul 内部分解为 mm/bmm**：保持 CompositeImplicitAutograd 语义，forward AD 自然透传
3. **注册 ForwardAD dispatch key 上的 matmul 实现**：专门为 forward AD 场景提供 JVP 计算
