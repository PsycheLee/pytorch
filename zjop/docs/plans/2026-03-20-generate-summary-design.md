# Generate Summary Excel Design

## 1. 目标 (Purpose)
基于已包含性能与精度结果的 `tests_final.xlsx`，生成一个仅保留业务基础信息与最终测试结果的轻量级 Summary Excel 文件 (`tests_summary.xlsx`)。

## 2. 约束与需求 (Constraints & Requirements)
- **保留列**：保留 `source_model`, `count`, `spec` 以及新追加的结果列 (`eager_perf_us`, `inductor_perf_us`, `result_status`)。
- **删除列**：删除所有与算子输入参数相关的列，具体特征为：列名包含 `input_`、`arg_` 或者是 `activation`。
- **源文件保护**：原文件 `tests_final.xlsx` 必须保持不变。

## 3. 架构与组件设计 (Architecture & Components)
1. **主控脚本** (`generate_summary.py`)：使用 `pandas` 加载 `tests_final.xlsx` 的所有 sheet。
2. **列过滤模块**：
   - 遍历每个 sheet 的 `columns`。
   - 使用 Python 的字符串匹配或正则：`if not (col.startswith('input_') or col.startswith('arg_') or col == 'activation')` 来决定保留哪些列。
3. **数据写入模块**：
   - 使用 `pd.ExcelWriter` 将过滤后的各个 DataFrame 写入新的 `tests_summary.xlsx` 文件。

## 4. 错误处理 (Error Handling)
- 兼容不同 sheet 中可能存在的非标准参数列名。通过基于明确前缀的排除策略，可以确保未知列（如果有的话）默认被保留，防止丢失潜在的重要业务信息。