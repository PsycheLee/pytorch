# Generate Final Test Status Excel Design

## 1. 目标 (Purpose)
将分布在多个源文件中的测试结果数据提取、转换并合并到用户提供的业务跟踪模板文件 `测试情况.xlsx` 中。

## 2. 约束与需求 (Constraints & Requirements)
- **数据源**：
  - `tests_final.xlsx`：提供用例的所有入参组合信息。
  - `tests_summary.xlsx`：提供测试结果状态（`result_status`）与 Inductor 性能（`inductor_perf_us`）。
- **目标文件保护**：直接修改 `D:\codeRepo\pytorch\zjop\测试情况.xlsx`，必须在保留原表格结构的基础上进行扩充填充，不能删除原表骨架，算子名称如果缺失需补齐，每个用例占一行。
- **填充规则**：
  - **测试例 (C列)**：对应算子的名称（如 `add_mm`, `bmm` 等）。
  - **入参、shape等 (D列)**：将所有形如 `input_X_shape`, `input_X_dtype`, `arg_X`, `activation` 等入参列拼接为可读的字符串。
  - **当前版本能力（精度）(E列)**：
    - 完全通过 -> 填 "通过"
    - 精度问题 -> 填提取到的详细精度信息（如 `精度问题: 11 / 9961472 (0.0%)`）
    - 编译报错 -> 填 "编译报错" 或 "Catlass编译报错"
    - RuntimeError -> 填 "RuntimeError"
    - 其他问题 -> 填对应的错误类型
  - **问题组件 (F列)**：
    - 如果是 `Catlass编译报错` -> 填 "catlass"
    - 如果是 `精度问题`、`编译报错`、`RuntimeError`、`其他问题` -> 填 "NPU IR"
    - 如果 "通过" -> 留空
  - **当前版本能力（性能）(G列)**：填入 `inductor_perf_us`，若为空则不填。

## 3. 架构与组件设计 (Architecture & Components)
1. **数据合并提取模块**：利用 Pandas 同时读取 `tests_final.xlsx` 和 `tests_summary.xlsx`，通过 `sheet_name` 和行索引匹配对齐数据，并组合 `D` 列需要的入参字符串。
2. **逻辑转换模块**：根据 `result_status` 进行分支判断，生成对应的 E 列和 F 列内容。
3. **表格写入模块**：
   - 构造一个全新的 Pandas DataFrame 包含计算出的全量行（每一行对应一个算子的一个测试用例）。
   - 将该 DataFrame 中的字段映射到 `测试情况.xlsx` 的对应列上（即 C, D, E, F, G 列），其他无关列如 A, B, H 等留空或按照首行规则填充。
   - 覆盖写入 `测试情况.xlsx`。

## 4. 错误处理 (Error Handling)
- 遇到空的或缺失的性能数据、日志结果，程序应该填充为空（NaN），防止报错崩溃。
- 参数拼接时注意过滤掉内容为空的参数列，保证输出字符串整洁。