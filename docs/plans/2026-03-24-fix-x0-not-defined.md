# Fix `x0 is not defined` Error Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 修复 factory reduction 时由于 `find_axis_in_load_store` 判定过严导致跳过 `x0` 变量声明进而引发的 `x0 is not defined` 编译报错问题。

**Architecture:** 调整 `TritonKernel.find_axis_in_load_store` 函数的匹配逻辑，移除必须包含 `tl.load` 或 `tl.store` 的限制，只要相关代码块（loads, compute, stores, post_loop_store）中包含了独立的目标符号，即判定为需要该轴的循环与变量声明。同时清理之前为了排查问题而添加的各种 `[wz debug]` 打印。

**Tech Stack:** Python, PyTorch (torch_npu inductor codegen)

---

### Task 1: 扩大 `find_axis_in_load_store` 的查找范围并清理 debug 打印

**Files:**
- Modify: `d:\codeRepo\pytorch\torch_npu\_inductor\codegen\triton.py`
- Modify: `d:\codeRepo\pytorch\torch_npu\_inductor\codegen\kernel_analysis.py`

**Step 1: Write minimal implementation**

1. 修改 `d:\codeRepo\pytorch\torch_npu\_inductor\codegen\triton.py` 中的 `find_axis_in_load_store` 函数：
```python
    def find_axis_in_load_store(self, range_val):
        if not range_val:
            return False
        for line in self.loads._lines:
            if self.is_isolated_symbol(line, range_val):
                return True
        for line in self.compute._lines:
            if self.is_isolated_symbol(line, range_val):
                return True
        for line in self.post_loop_store._lines:
            if isinstance(line, DeferredLine):
                line = line.line
            if self.is_isolated_symbol(line, range_val):
                return True
        for line in self.stores._lines:
            if isinstance(line, DeferredLine):
                line = line.line
            if self.is_isolated_symbol(line, range_val):
                return True
        return False
```

2. 清理 `triton.py` 中之前添加的 `[wz debug]` 打印（搜索替换或者手动删除）。
3. 清理 `kernel_analysis.py` 中之前添加的 `[wz debug]` 打印。

**Step 2: Run test to verify it passes**

Run: 用户在终端中执行测试脚本 `python d:\codeRepo\pytorch\test_qianchuan.py` 
Expected: 脚本能够顺利运行结束，并且生成的 triton kernel 正常包含 `x0 = ...` 的定义，不再报 `NameError('x0 is not defined')` 错误。

**Step 3: Commit**

```bash
git add torch_npu/_inductor/codegen/triton.py torch_npu/_inductor/codegen/kernel_analysis.py
git commit -m "fix: relax find_axis_in_load_store check to fix missing index var in factory reduction"
```