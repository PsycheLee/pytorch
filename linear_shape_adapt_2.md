# S1BLOCK_SUB 动态Shape适配方案

## 1. 问题背景

第二个测试用例（动态Shape）失败，错误信息为：
```
NameError: name 'S1BLOCK_SUB' is not defined
```

这是在 Triton 代码生成阶段发生的错误，错误代码为：
```python
_tmp6 = tl.full([S1BLOCK_SUB, X0BLOCK_SUB, R1BLOCK_SUB], 0, tl.float32)
```

`S1BLOCK_SUB` 变量没有定义就被使用了。

---

## 2. S1BLOCK_SUB 生成流程分析

### 2.1 整体流程

```
┌─────────────────────────────────────────────────────────────────────────────────┐
│                           S1BLOCK_SUB 生成流程                                  │
├─────────────────────────────────────────────────────────────────────────────────┤
│                                                                                 │
│  1. select_golden_varlist()                                                    │
│     └─> 根据 indexing 分析，选择 golden variable list                           │
│         - 如果找到最长的匹配索引：golden_var_list = [x for x in longest if x   │
│           in tiling_axis]                                                      │
│         - 如果没找到：golden_var_list = [x.symbol() for x in tiling_axis]     │
│                                                                                 │
│  2. dense_size_list()                                                           │
│     └─> 生成 BLOCK_SUB 参数列表                                                 │
│         for var in golden_var_list:                                            │
│             sizes[i] = f"{axis.name.upper()}BLOCK_SUB"  # 如 S1BLOCK_SUB       │
│                                                                                 │
│  3. dense_size_str()                                                            │
│     └─> 将列表转换为字符串                                                     │
│         return f"[{', '.join(sizes)}]"  # 如 [S1BLOCK_SUB, X0BLOCK_SUB]       │
│                                                                                 │
│  4. codegen_kernel() - add_autotune_args()                                     │
│     └─> 生成 kernel 函数参数                                                   │
│         for axis in tiling_axis:                                               │
│             argdefs.append(f"{axis.name.upper()}BLOCK_SUB")                   │
│                                                                                 │
│  5. Triton 代码生成                                                            │
│     └─> 使用 dense_size_str() 生成 tl.full() 调用                             │
│         _tmp6 = tl.full([S1BLOCK_SUB, ...], 0, tl.float32)                   │
│                                                                                 │
└─────────────────────────────────────────────────────────────────────────────────┘
```

### 2.2 关键函数分析

#### 2.2.1 select_golden_varlist() - triton.py 第1298行

```python
def select_golden_varlist(self):
    longest = None
    maximum_length = 0
    self.golden_var_list = None

    # 遍历所有 load/store indexing
    for index in self.load_store_indexing:
        index = index.subs(V.graph.sizevars.var_to_val)
        analyze = IndexAnalysis(self, index)
        # 选择最长的且所有tiling axis都在var_list中的作为gold
        if len(analyze.var_list) > maximum_length and self.all_tiling_in_var_list(analyze.var_list):
            longest = analyze.var_list
            maximum_length = len(longest)

    # 如果没有找到，使用 fallback
    if not longest:
        if self.find_reduction_node is not None and self.load_store_index_in_all_tiling_list() is False:
            self.golden_var_list = self.parse_golden_from_load_store_index()
        else:
            self.golden_var_list = tuple([x.symbol() for x in self.tiling_axis]) if self.tiling_axis else []
    else:
        self.golden_var_list = tuple([x for x in longest if x in self.tiling_axis]) if self.tiling_axis else []
```

**关键点**：
- `self.golden_var_list` 是从 `self.tiling_axis` 中选择的符号列表
- 每个符号对应一个 `BLOCK_SUB` 参数

#### 2.2.2 dense_size_list() - triton.py 第1323行

```python
def dense_size_list(self) -> List[str]:
    if self.inside_reduction:
        if not self.reduce_analysis:
            self.reduce_analysis = ReductionAnalysis(self)
        if self.is_contiguous_reduction():
            return self.reduce_analysis.dense_post_reduction_list()
        return self.reduce_analysis.dense_size_list()

    if not self.golden_var_list:
        self.select_golden_varlist()

    golden_var_list = self.golden_var_list if self.golden_var_list else [x.symbol() for x in self.tiling_axis]
    if golden_var_list is None:
        raise RuntimeError("assert golden_var_list is None")
    
    sizes = [None for _ in golden_var_list]
    for i, var in enumerate(reversed(golden_var_list)):
        axis = self.range_tree_nodes[var]
        sizes[i] = f"{axis.name.upper()}BLOCK_SUB"
    return sizes
```

**关键点**：
- `golden_var_list` 中的每个符号生成一个 `BLOCK_SUB` 参数
- 参数名格式：`{axis.name.upper()}BLOCK_SUB`，如 `S1BLOCK_SUB`

#### 2.2.3 add_autotune_args() - triton.py 第725行

```python
def add_autotune_args(self, argdefs):
    for axis in self.split_axis:
        argdefs.append(ArgName(f"{axis.name.upper()}BLOCK", is_constexpr=True))

    for axis in self.tiling_axis:
        if axis.name[0] == 'r' and self.persistent_reduction:
            continue
        if axis.is_no_loop_axis:
            continue
        argdefs.append(ArgName(f"{axis.name.upper()}BLOCK_SUB", is_constexpr=True))
```

**关键点**：
- 为 `tiling_axis` 中的每个 axis 添加 `BLOCK_SUB` 参数

### 2.3 问题根源

当 `gold` 和 `tiling_axis` 长度不匹配时，我们选择跳过分析（之前在 `kernel_analysis.py` 中的修复），这导致：

1. `golden_var_list` 中可能不包含 `s1` 符号
2. 但 `dense_size_list()` 会使用 `[x.symbol() for x in tiling_axis]` 作为 fallback
3. 这导致生成了 `S1BLOCK_SUB` 参数引用
4. 但 `add_autotune_args()` 只为 `tiling_axis` 中实际存在的 axis 生成参数
5. 结果：代码中引用了 `S1BLOCK_SUB`，但参数列表中没有定义

---

## 3. 适配方案

### 3.1 方案一：确保 golden_var_list 和 tiling_axis 一致（推荐）

**思路**：在 `select_golden_varlist()` 函数中，确保生成的 `golden_var_list` 长度与 `tiling_axis` 一致。

**修改位置**：triton.py 第1315-1317行

```python
# 原有代码
if not longest:
    if self.find_reduction_node is not None and self.load_store_index_in_all_tiling_list() is False:
        self.golden_var_list = self.parse_golden_from_load_store_index()
    else:
        self.golden_var_list = tuple([x.symbol() for x in self.tiling_axis]) if self.tiling_axis else []
else:
    self.golden_var_list = tuple([x for x in longest if x in self.tiling_axis]) if self.tiling_axis else []

# 修改后
if not longest:
    if self.find_reduction_node is not None and self.load_store_index_in_all_tiling_list() is False:
        self.golden_var_list = self.parse_golden_from_load_store_index()
    else:
        # 确保 golden_var_list 包含所有 tiling_axis 的符号
        self.golden_var_list = tuple([x.symbol() for x in self.tiling_axis]) if self.tiling_axis else []
else:
    gold_vars = tuple([x for x in longest if x in self.tiling_axis]) if self.tiling_axis else []
    # 对于动态 Shape，可能存在 golden_var_list 长度小于 tiling_axis 的情况
    # 使用 tiling_axis 中的符号补充
    if len(gold_vars) < len(self.tiling_axis):
        # 获取缺失的符号
        missing_symbols = [x.symbol() for x in self.tiling_axis if x.symbol() not in gold_vars]
        gold_vars = gold_vars + tuple(missing_symbols)
    self.golden_var_list = gold_vars
```

### 3.2 方案二：在 dense_size_list 中添加一致性检查

**思路**：在 `dense_size_list()` 函数中添加检查，确保生成的 `sizes` 列表长度与实际需要的参数一致。

**修改位置**：triton.py 第1337-1341行

```python
# 原有代码
sizes = [None for _ in golden_var_list]
for i, var in enumerate(reversed(golden_var_list)):
    axis = self.range_tree_nodes[var]
    sizes[i] = f"{axis.name.upper()}BLOCK_SUB"
return sizes

# 修改后
sizes = [None for _ in golden_var_list]
for i, var in enumerate(reversed(golden_var_list)):
    try:
        axis = self.range_tree_nodes[var]
        sizes[i] = f"{axis.name.upper()}BLOCK_SUB"
    except KeyError:
        # 对于表达式符号（如 s1），使用符号名称直接生成
        sizes[i] = f"{var.name.upper()}BLOCK_SUB"

# 如果 sizes 长度小于 tiling_axis，补充默认参数
if len(sizes) < len(self.tiling_axis):
    missing_axes = [x for x in self.tiling_axis if x.symbol() not in golden_var_list]
    for axis in missing_axes:
        sizes.append(f"{axis.name.upper()}BLOCK_SUB")

return sizes
```

### 3.3 方案三：统一 tiling_axis 和 golden_var_list 的处理

**思路**：在 `kernel_analysis.py` 中，不跳过分析，而是确保 `gold` 和 `tiling_axis` 长度保持一致。

**修改位置**：kernel_analysis.py 第195行附近

```python
# 原有代码
if len(self.gold) != len(self.tiling_axis):
    log.debug("[Dynamic Shape] gold length %d != tiling_axis length %d, skipping flatten analysis",
              len(self.gold), len(self.tiling_axis))

# 修改后
if len(self.gold) != len(self.tiling_axis):
    log.debug("[Dynamic Shape] gold length %d != tiling_axis length %d, adjusting",
              len(self.gold), len(self.tiling_axis))
    # 使用 tiling_axis 调整 gold 长度
    if len(self.gold) < len(self.tiling_axis):
        # gold 太短，从 tiling_axis 补充符号
        self.gold = self.gold + tuple(self.tiling_axis[len(self.gold):])
    else:
        # gold 太长，截断
        self.gold = self.gold[:len(self.tiling_axis)]
```

---

## 4. 推荐方案

**推荐方案一**：在 `select_golden_varlist()` 中确保 `golden_var_list` 长度与 `tiling_axis` 一致。

**原因**：
1. 这是问题的根源，在源头解决问题
2. 不影响其他模块的逻辑
3. 代码修改相对简单

---

## 5. 实施步骤

1. 修改 `triton.py` 中的 `select_golden_varlist()` 函数（第1315-1317行）
2. 确保 `golden_var_list` 包含所有 `tiling_axis` 中的符号
3. 重新运行测试验证修复效果
