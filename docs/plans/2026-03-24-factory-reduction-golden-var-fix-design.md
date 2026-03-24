# Factory Reduction Golden Var List Fix Design

## 1. 问题背景 (Context)
在运行无输入数据加载（如 factory reduction）的测试用例（如 `test_qianchuan.py`）时，`torch_npu` 的 inductor 抛出错误：`RuntimeError("assert gold must have same length as tiling_axis")`。
该报错发生在 `kernel_analysis.py#L191`，根本原因在于 factory reduction 没有 load 操作，其 `load_store_indexing` 仅包含 store 索引（如 `[x0]`），缺少归约轴 `r1`。
这导致在 `select_golden_varlist` 函数中通过 `parse_golden_from_load_store_index` 解析得到的变量列表长度小于 `tiling_axis` 的长度。

## 2. 设计方案 (Design Approach)
**采用方案：在 `select_golden_varlist` 函数末尾统一对 `self.golden_var_list` 进行校验和补齐。**
- 当 `self.golden_var_list` 生成后，将其与 `self.tiling_axis` 进行比对。
- 如果 `self.tiling_axis` 中的某个轴（如 `r1`）没有出现在 `self.golden_var_list` 中，则将其追加到 `self.golden_var_list` 末尾。
- 确保 `self.golden_var_list` 最终的数据类型为 `tuple`，且长度和 `self.tiling_axis` 严格一致。

## 3. 预期修改位置 (Implementation Target)
文件：`d:\codeRepo\pytorch\torch_npu\_inductor\codegen\triton.py`
函数：`TritonKernel.select_golden_varlist(self)`
在函数末尾（检查 `self.golden_var_list is None` 前）添加逻辑：
```python
        if self.golden_var_list is not None and self.tiling_axis:
            golden_list = list(self.golden_var_list)
            for x in self.tiling_axis:
                sym = x.symbol()
                if sym not in golden_list:
                    golden_list.append(sym)
            self.golden_var_list = tuple(golden_list)
```

## 4. 成功标准 (Success Criteria)
- Factory reduction 类型的 kernel 能正常推导 `golden_var_list` 并通过 `analyze_index` 的校验。
- `test_qianchuan.py` 能够顺利编译，不再报 `gold must have same length as tiling_axis` 的错误。