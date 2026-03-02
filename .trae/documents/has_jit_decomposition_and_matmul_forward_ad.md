# has_jit_decomposition 与 matmul Forward AD 机制解析

## 问题：has_jit_decomposition("aten::matmul") 会先检测 matmul 在 CompositeImplicitAutograd 有没有注册分解吗？

**答案：不会。** `has_jit_decomposition` 检查的是完全不同的另一套表。

---

## 1. `has_jit_decomposition` 到底检查什么？

实现如下：

```cpp
// torch/csrc/jit/runtime/decomposition_registry.cpp
bool has_jit_decomposition(const FunctionSchema& schema) {
  return GetDecompositionFunction(schema).has_value();
}
```

`GetDecompositionFunction` 查找的是 `schema_to_decomposition`，而该映射由 **`GetDecompositionMapping()`** 填充，后者来自 **代码生成**：

```cpp
// decomposition_registry.cpp - loadModule()
const auto& mappings = GetDecompositionMapping().getAllKeysAndValues();
for (const auto& pair : mappings) {
  schema_to_decomposition[schema] = graph;
}
```

生成脚本 `torchgen/decompositions/gen_jit_decompositions.py` 从 **`torch.jit._decompositions.decomposition_table`** 读取并生成：

```python
from torch.jit._decompositions import decomposition_table
# ...
for schema, scripted_func in decomposition_table.items():
    decomposition_mappings.append(...)
```

当前 `decomposition_registry_util.cpp` 的生成结果只有 `var` 和 `var_decomposition`，**没有 matmul**：

```cpp
static const OperatorMap<std::string> decomposition_mapping {
   {"aten::var.correction(...)", "var_decomposition"},
   {"aten::var(...)", "var"},
};
```

结论：**`has_jit_decomposition` 只查 JIT 分解表（由 `torch.jit._decompositions.decomposition_table` 代码生成），与 CompositeImplicitAutograd 的注册无关。**

---

## 2. 那 CUDA 上 matmul 的 Forward AD 为什么能工作？

关键在于：**matmul 的分解发生在 dispatch 层面，而不是 fallback JIT 分解。**

- `native_functions.yaml` 中 matmul 声明了 `CompositeImplicitAutograd: matmul`
- 当调用 `matmul` 时，dispatcher 会先走到 `CompositeImplicitAutograd` 这个 key，执行其分解实现（`torch._decomp.decompositions` 中的 matmul）
- 分解后的实现会调用 `mm`、`bmm`、`mv`、`dot` 等基础算子
- 这些基础算子在 `derivatives.yaml` 中有 `result:` 公式（Forward AD），forward AD 在它们上面正确传播

因此：**在 CUDA 上，matmul 的 forward AD 通过 CompositeImplicitAutograd 的 dispatch 层分解实现，从不依赖 `has_jit_decomposition`。**

---

## 3. `has_jit_decomposition` 何时被调用？

只有在 **VariableType 需要计算 forward AD，但 `derivatives.yaml` 里没有该算子的 `result:` 公式** 时，才会尝试 JIT 分解作为 fallback：

```python
# tools/autograd/gen_variable_type.py
try_jit_decomposition = (
    requires_derivative
    and len(fw_derivatives) == 0   # 没有 forward grad 公式
    and (not modifies_arguments(f))
    and (not returns_void)
)
```

- matmul 没有 `result:`，所以 `fw_derivatives` 为空 → `try_jit_decomposition = True`
- **CUDA**：matmul 在 dispatch 阶段就已被 CompositeImplicitAutograd 分解，不会走到 VariableType 的 matmul 包装器，也就不会触发 `run_jit_decomposition_with_args_for_jvp` / `has_jit_decomposition`
- **NPU**：matmul 被直接注册到 PrivateUse1，dispatch 直接进 NPU kernel，绕过了 CompositeImplicitAutograd。于是会走到 VariableType，需要 fallback，调用 `has_jit_decomposition("aten::matmul")` 返回 false（JIT 表里没有 matmul），从而报错

---

## 4. 总结表

| 问题 | 答案 |
|------|------|
| `has_jit_decomposition` 会检查 matmul 在 CompositeImplicitAutograd 有无分解吗？ | **不会**。它只查 `torch.jit._decompositions.decomposition_table` 生成的那张表（目前只有 var 等少量算子）。 |
| CompositeImplicitAutograd 和 JIT 分解表的关系？ | **彼此独立**。CompositeImplicitAutograd 是 dispatch 层的分解实现；JIT 分解表是 VariableType 在缺少 forward AD 公式时的 fallback。 |
| CUDA 上 matmul 的 forward AD 如何工作？ | 通过 CompositeImplicitAutograd 在 dispatch 时分解为 mm/bmm 等，这些基础算子有 forward AD，**不依赖** `has_jit_decomposition`。 |
| NPU 上 matmul 为何报错？ | NPU 直接实现了 matmul，跳过了 CompositeImplicitAutograd。VariableType 需要 fallback 到 JIT 分解，但 JIT 表里没有 matmul，`has_jit_decomposition` 返回 false，从而报错。 |
