# Fix `indexing_code` Drop Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 修复在非最后一个 tiling axis（如 factory reduction 中的 `x0`）时，由于错误的空判断导致 `indexing_code`（循环内变量声明）被丢弃，引发 `x0 is not defined` 的问题。

**Architecture:** 调整 `TritonKernel.codegen_body` 内部 `codegen_range` 函数的分支逻辑，使用更严谨的 `find_axis_in_load_store(range_val)` 替代原先直接通过 `len(self.loads._lines) == 0 and len(self.stores._lines) == 0` 的强行判定。

**Tech Stack:** Python, PyTorch (torch_npu inductor codegen)

---

### Task 1: 修正 `codegen_range` 中的非最后 tiling axis 判定逻辑

**Files:**
- Modify: `d:\codeRepo\pytorch\torch_npu\_inductor\codegen\triton.py`

**Step 1: Write minimal implementation**

修改 `d:\codeRepo\pytorch\torch_npu\_inductor\codegen\triton.py` 中的 `codegen_range` 函数，定位到 `elif range_val.is_tiling_axis:` 分支：

```python
            # tiling axis and but not last tiling
            elif range_val.is_tiling_axis:
                do_indent = False
                have_load_store = self.find_axis_in_load_store(range_val)
                if not have_load_store:
                    do_indent = False
                    indexing_code = None
                if not range_val.is_no_loop_axis:
                    do_indent = True
                    self.body.writeline(f"for loop_{range_val.name} in range(loops_{range_val.name}):")
                loop_body(index, indexing_code, is_last_axis, do_indent=do_indent)
```

**Step 2: Run test to verify it passes**

Run: 用户在终端中执行测试脚本 `python d:\codeRepo\pytorch\test_qianchuan.py` 
Expected: 脚本能够顺利运行结束，生成的 triton kernel 正常包含 `x0 = ...` 和 `x0_mask = ...` 的定义，不再报 `NameError('x0 is not defined')` 错误。

**Step 3: Commit**

```bash
git add torch_npu/_inductor/codegen/triton.py
git commit -m "fix: use find_axis_in_load_store to prevent dropping indexing_code for non-last tiling axis"
```