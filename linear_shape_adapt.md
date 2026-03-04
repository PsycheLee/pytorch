# torch_npu 动态Shape适配方案

## 1. 背景

本文档描述了如何将 torch_npu 的 codegen 模块适配到 PyTorch 的动态 Shape 支持。主要参考了 PyTorch 官方 `torch/_inductor/sizevars.py` 中对动态 shape 的处理方式。

## 2. PyTorch 官方动态 Shape 处理方式

### 2.1 symbolic_hint 函数

PyTorch 官方的 `sizevars.py` 提供了 `symbolic_hint` 方法：

```python
def symbolic_hint(self, expr: Union[Expr, int]) -> Union[Expr, int]:
    if isinstance(expr, int):
        return expr
    # Substitute all hints into expr, but leave unbacked symints alone
    expr = self.simplify(expr)
    if not isinstance(expr, Expr):
        assert isinstance(expr, int)
        return expr
    free_symbols = expr.free_symbols
    if not free_symbols:
        try:
            return int(expr)
        except TypeError:
            return expr  # inf/nan/I
    expr = self.remove_precomputed_replacements(expr)
    return sympy_subs(expr, self.var_to_val)
```

**关键点**：
- `symbolic_hint` 尝试将所有有值的符号替换为实际值
- 保留未绑定的 symint（如 s1）不变
- 如果表达式可以求值，返回整数；否则返回符号表达式

### 2.2 size_hint 函数

```python
def size_hint(self, expr: Union[Expr, int], *, fallback: Optional[int] = None) -> int:
    out = self.symbolic_hint(expr)
    if not isinstance(out, (int, sympy.Integer)) and fallback is not None:
        # Use the provided heuristic fallback hint
        ...
        return fallback
```

**关键点**：
- 提供 fallback 值作为后备
- 当无法确定值时使用 fallback

### 2.3 动态 Shape 的比较操作

PyTorch 官方在比较操作中会先检查值是否可确定：

```python
# 伪代码示例
if isinstance(val, (int, sympy.Integer)):
    # 直接比较
    if val > 1:
        ...
else:
    # 使用 sympy 进行符号比较
    from sympy import Lt, Gt, Le, Ge
    cond = Lt(val, bound)  # 创建符号比较
    try:
        result = bool(cond)  # 尝试求值
    except:
        result = False  # 无法确定时返回 False
```

## 3. torch_npu 需要适配的函数

### 3.1 kernel_analysis.py 中的 analyze_index 函数

**问题**：
- 第 190-195 行的逻辑有问题：
  - 第 191 行：`if len(self.gold) != len(self.tiling_axis):` 会抛出异常
  - 第 194-195 行：`all_tiling_in_var_list` 函数定义在 if 块内部，但在外部被调用

**适配方案**：
- 将 `all_tiling_in_var_list` 函数定义移到 `analyze_index` 开头
- 当 gold 和 tiling_axis 长度不匹配时，使用符号比较或回退逻辑

**修改后的代码**：
```python
def analyze_index(self, nddma=False):
    if isinstance(self.index, sympy.Integer):
        return
    if not self.kernel.golden_var_list:
        self.kernel.select_golden_varlist()
        self.gold = self.kernel.golden_var_list

    if self.gold is None:
        raise RuntimeError("assert gold must not be None")

    # 将函数定义移到外部
    def all_tiling_in_var_list():
        return all([x in self.var_list for x in self.tiling_axis])

    if len(self.gold) != len(self.tiling_axis):
        # 对于动态 shape，可能出现长度不匹配的情况
        # 使用保守策略：跳过展开维度分析
        log.debug("[Dynamic Shape] gold length %d != tiling_axis length %d, skipping flatten analysis",
                  len(self.gold), len(self.tiling_axis))
        # 不抛出异常，继续执行
```

### 3.2 其他函数的动态 Shape 适配

#### 3.2.1 num_splits 函数

**问题**：
- 第 91 行：`numel_hint == 1` 直接与整数比较会失败
- 当 `numel_hint` 是 sympy 表达式（如 `s1` 或 `400*s1`）时，无法与整数直接比较
- 错误信息：`cannot determine truth value of Relational`

**适配方案**：
```python
# 原有代码
if numel_hint == 1:
    split = inner_reduction_splits(reduction_ranges)
    return ReductionHint.INNER, split
return ReductionHint.DEFAULT, 1

# 修改后
# 使用 _is_static 检查后再比较
if _is_static(numel_hint) and numel_hint == 1:
    split = inner_reduction_splits(reduction_ranges)
    return ReductionHint.INNER, split
# 如果 numel_hint 不是静态值，返回 DEFAULT
return ReductionHint.DEFAULT, 1
```

**或者更简洁的方式**：
```python
# 使用符号比较（如果需要支持更复杂的判断）
from sympy import Eq
if Eq(numel_hint, 1):
    try:
        if bool(numel_hint == 1):
            split = inner_reduction_splits(reduction_ranges)
            return ReductionHint.INNER, split
    except:
        pass
return ReductionHint.DEFAULT, 1
```

#### 3.2.2 reduction_split_factor 函数

**当前状态**：已经适配

**适配策略**：使用 `V.graph.sizevars.symbolic_hint` 获取提示值

#### 3.2.3 detect_flattened_dims 函数

**问题**：访问 `kernel.range_tree_nodes_removed[var]` 时可能抛出 KeyError

**适配方案**：添加 try-except 处理

```python
# 原有代码
if (var in kernel.range_tree_nodes):
    numel = kernel.range_tree_nodes[var].length
else:
    numel = kernel.range_tree_nodes_removed[var].length

# 修改后
if (var in kernel.range_tree_nodes):
    numel = kernel.range_tree_nodes[var].length
else:
    try:
        numel = kernel.range_tree_nodes_removed[var].length
    except KeyError:
        # 对于表达式（如 400*s1），跳过此轴
        return
```

#### 3.2.4 rebuild_flattened_dims 函数

**问题**：访问 `kernel.range_tree_nodes_removed[var]` 时可能抛出 KeyError

**适配方案**：添加 try-except 处理

#### 3.2.5 analyze_modular_expression 函数

**问题**：
- `gcd(coeff, mod)` 调用可能失败，因为 coeff 可能是 sympy 表达式
- `max_remainder_sum < mod` 比较可能失败

**适配方案**：
```python
# 修复 gcd 调用
try:
    coeff_int = int(coeff) if hasattr(coeff, '__int__') else 1
    gcd_val = gcd(coeff_int, mod)
except:
    gcd_val = 1

# 修复比较操作
from sympy import Lt
can_split_condition = Lt(max_remainder_sum, mod)
try:
    can_split = bool(can_split_condition)
except:
    can_split = False  # 保守估计：不允许分割
```

#### 3.2.6 calculate_max_remainder 函数

**问题**：`min(divisor_or_mod - 1, coeff * (length - 1))` 可能失败

**适配方案**：使用 sympy.Min

```python
# 原有代码
return min(divisor_or_mod - 1, coeff * (length - 1))

# 修改后
from sympy import Min
return Min(divisor_or_mod - 1, coeff * (length - 1))
```

#### 3.2.7 transform_dims_in_indexing 函数

**问题**：当 `analyse_res["can_split_all"]` 为 False 时会抛出异常

**适配方案**：
```python
# 原有代码
if not analyse_res["can_split_all"]:
    raise RuntimeError(...)

# 修改后
if not analyse_res.get("can_split_all", True):
    log.debug("[Dynamic Shape] Cannot split expression, using original: %s", index_expr)
    # 不抛出异常，跳过分割步骤
    continue
```

#### 3.2.8 analyze_floordiv_expression 函数

**问题**：
- 第 549 行：`if max_remainder_sum < divisor:` 直接比较 sympy 表达式会失败
- 当 `max_remainder_sum` 是 sympy 表达式时，无法与整数直接比较

**适配方案**：
```python
# 原有代码
if max_remainder_sum < divisor:
    result["can_split"] = True
    result["reason"] = f"expr can split, max_remainder_sum {max_remainder_sum} < divisor {divisor}"
else:
    result["reason"] = f"expr can not split, max_remainder_sum {max_remainder_sum} >= divisor {divisor}"

# 修改后
from sympy import Lt
try:
    can_split = bool(Lt(max_remainder_sum, divisor))
except:
    can_split = False  # 保守估计：不允许分割

if can_split:
    result["can_split"] = True
    result["reason"] = f"expr can split, max_remainder_sum {max_remainder_sum} < divisor {divisor}"
else:
    result["reason"] = f"expr can not split, max_remainder_sum {max_remainder_sum} >= divisor {divisor}"
```

#### 3.2.9 eliminate_modular 函数中的 get_symbol_length

**问题**：
- 第 859 行：`if length == numel:` 直接比较 sympy 表达式会失败

**适配方案**：
```python
# 原有代码
length = term.eval(numel, lower, upper)
if length == numel:
    return expr

# 修改后
length = term.eval(numel, upper, lower)
from sympy import Eq
try:
    if bool(Eq(length, numel)):
        return expr
except:
    pass
```

#### 3.2.10 substituted_dims_in_indexing 函数

**问题**：
- 第 241 行：`if node.length != numel:` 直接比较 sympy 表达式会失败
- 当 `node.length` 或 `numel` 是 sympy 表达式时，无法直接比较

**适配方案**：
```python
# 原有代码
if node.length != numel:
    log.debug("sub nodes (expr%s, numel:%d) can not substitute parent node(%s:%d)",
              expr, numel, node.symbol(), node.length)
    continue

# 修改后
from sympy import Ne
try:
    if bool(Ne(node.length, numel)):
        log.debug("sub nodes (expr%s, numel:%d) can not substitute parent node(%s:%d)",
                  expr, numel, node.symbol(), node.length)
        continue
except:
    # 如果无法比较，跳过
    pass
```

## 4. 适配原则总结

### 4.1 核心原则

1. **使用 symbolic_hint 获取提示值**
   - 使用 `V.graph.sizevars.symbolic_hint(expr)` 获取可用的提示值
   - 对于无法确定的值，提供合理的默认值或 fallback

2. **使用 sympy 进行符号操作**
   - 比较操作使用 `sympy.Lt`, `sympy.Gt`, `sympy.Le`, `sympy.Ge`
   - 极值操作使用 `sympy.Min`, `sympy.Max`

3. **添加异常处理**
   - 对于可能抛出 KeyError 的操作，添加 try-except
   - 对于可能失败的比较操作，使用 try-except 包装

4. **保守策略**
   - 当无法确定时，使用保守的默认值
   - 不抛出异常，而是跳过有问题的步骤

### 4.2 代码审查清单

- [ ] 检查是否有直接与整数比较 sympy 表达式的情况
- [ ] 检查是否有调用 Python 内置函数（min, max, gcd）处理 sympy 表达式
- [ ] 检查是否有访问字典键时可能抛出 KeyError
- [ ] 检查是否有假设表达式是静态值的情况
