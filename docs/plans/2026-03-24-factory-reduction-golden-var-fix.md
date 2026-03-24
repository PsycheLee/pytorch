# Factory Reduction Golden Var List Fix Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** 修复 factory reduction 时由于没有 load 操作导致 `tiling_axis` 与 `golden_var_list` 长度不一致进而引发编译报错的问题。

**Architecture:** 在 `TritonKernel.select_golden_varlist` 函数生成 `self.golden_var_list` 后，检查并追加未被包含的 `tiling_axis`，以保证两者的长度严格一致。

**Tech Stack:** Python, PyTorch (torch_npu inductor codegen)

---

### Task 1: 补齐缺失的 `tiling_axis`

**Files:**
- Modify: `d:\codeRepo\pytorch\torch_npu\_inductor\codegen\triton.py`

**Step 1: Write the minimal implementation**

修改 `d:\codeRepo\pytorch\torch_npu\_inductor\codegen\triton.py` 中的 `select_golden_varlist` 函数：

```python
        if not longest:
            if self.find_reduction_node is not None and self.load_store_index_in_all_tiling_list() is False:
                self.golden_var_list = self.parse_golden_from_load_store_index()
            else:
                self.golden_var_list = tuple([x.symbol() for x in self.tiling_axis]) if self.tiling_axis else []
        else:
            self.golden_var_list = tuple([x for x in longest if x in self.tiling_axis]) if self.tiling_axis else []

        # Start of New Code: 补齐缺失的轴
        if self.golden_var_list is not None and self.tiling_axis:
            golden_list = list(self.golden_var_list)
            for x in self.tiling_axis:
                sym = x.symbol() if hasattr(x, 'symbol') else x
                if sym not in golden_list:
                    golden_list.append(sym)
            self.golden_var_list = tuple(golden_list)
        # End of New Code

        if self.golden_var_list is None:
            raise RuntimeError("assert self.golden_var_list is None")
```

**Step 2: Run test to verify it passes**

Run: `python D:\codeRepo\pytorch\test_qianchuan.py` (在用户的环境下运行该用例)
Expected: 能够成功编译并运行，不再抛出 `assert gold must have same length as tiling_axis` 的 RuntimeError 异常。

**Step 3: Commit**

```bash
git add torch_npu/_inductor/codegen/triton.py
git commit -m "fix: pad missing axes to golden_var_list for factory reductions"
```
