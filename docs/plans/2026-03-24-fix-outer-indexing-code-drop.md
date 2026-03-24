# Fix `indexing_code` Drop from Outer Check Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 修复 factory reduction 中因为 `loads` 和 `stores` 为空，导致外层错误地清空 `indexing_code`，进而引发 `x0 is not defined` 编译报错的问题。

**Architecture:** 彻底删除 `TritonKernel.codegen_body` 的 `codegen_range` 函数中外层的 `if len(self.loads._lines) == 0 and len(self.stores._lines) == 0:` 置空逻辑。将判断变量是否被使用的职责完全交给各个分支内部的 `find_axis_in_load_store(range_val)` 逻辑来处理。

**Tech Stack:** Python, PyTorch (torch_npu inductor codegen)

---

### Task 1: 删除 `codegen_range` 中错误的外层 `indexing_code` 清空逻辑并清理日志

**Files:**
- Modify: `d:\codeRepo\pytorch\torch_npu\_inductor\codegen\triton.py`

**Step 1: Write minimal implementation**

1. 定位到 `d:\codeRepo\pytorch\torch_npu\_inductor\codegen\triton.py` 的 `codegen_range` 函数。
2. 删除（或注释掉）外层的非空判断逻辑：
```python
            # do nothing except for writing porintwise
            # if len(self.loads._lines) == 0 and len(self.stores._lines) == 0:
            #     do_indent = False
            #     indexing_code = None
```
3. 同时清理刚才添加的为了追踪 `indexing_code` 生命周期的大量 `[wz debug]` 打印，恢复代码整洁。

**Step 2: Run test to verify it passes**

Run: 用户在终端中执行测试脚本 `python d:\codeRepo\pytorch\test_qianchuan.py` (如果存在该文件) 或者其调用的主程序。
Expected: 脚本能够顺利运行结束，生成的 triton kernel 正常包含 `x0 = ...` 和 `x0_mask = ...` 的定义，不再报 `NameError('x0 is not defined')` 错误。

**Step 3: Commit**

```bash
git add torch_npu/_inductor/codegen/triton.py
git commit -m "fix: remove erroneous outer indexing_code drop logic for factory reductions"
```