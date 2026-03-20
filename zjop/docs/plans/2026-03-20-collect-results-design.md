# Collect Eager and Inductor Profiling Results Design

## 1. 目标 (Purpose)
解析本地的测试和性能 profiling 结果文件，提取出 Eager 模式性能、Inductor 模式性能以及测试精度状态，最后统一写入 `tests_final.xlsx` 表格的对应记录中。

## 2. 约束与需求 (Constraints & Requirements)
- **性能提取**：在 `prof_eager_<idx>` 和 `prof_inductor_<idx>` 下找到最新生成的目录（如 `triton_...`），读取其内的 `ASCEND_PROFILER_OUTPUT/op_statistic.csv`。如果 CSV 包含多行算子记录，则将 `Avg Time(us)` 字段的所有值求和作为总耗时。如果找不到相关文件，则跳过性能提取。
- **精度状态判断**：读取 `run_<op_name>.txt` 提取 Pytest 执行结果。
  - 若为 `PASSED`，填入 "通过"。
  - 若为 `FAILED`，通过分析异常堆栈，如果有 `AssertionError`（如 `Tensor-likes are not close` 等），填入 "精度问题"；如果有其他类型异常（如 `RuntimeError` 等），填入 "其他问题"。
  - 如果在日志中找不到对应的执行结果记录，则跳过该用例（即留空）。
- **结果回写**：将提取到的性能和状态添加为新的列（如 `eager_perf_us`, `inductor_perf_us`, `result_status`）并保存到原来的 `tests_final.xlsx` 中。

## 3. 架构与组件设计 (Architecture & Components)
1. **主控脚本** (`collect_results.py`)：使用 `pandas` 加载 `tests_final.xlsx` 中的所有 sheet，并遍历每行提取数据。
2. **性能提取模块**：
   - 使用 `glob` 或 `os.listdir` 匹配 profiling 子目录。
   - 使用 `os.path.getmtime` 找到最新目录。
   - 读取 CSV 并对 `Avg Time(us)` 进行 `sum()`。
3. **日志解析模块**：
   - 由于日志可能非常大，将每个 sheet 对应的日志先完整读入或分块正则匹配，预先提取出字典：`{case_idx: {"status": "FAILED/PASSED", "error_type": "AssertionError/..."}}`。
   - 在填表时直接查字典，实现 O(1) 的填充。
4. **数据回写**：
   - 将处理完的 DataFrame 保存回 `tests_final.xlsx`。

## 4. 错误处理 (Error Handling)
- 文件夹/文件不存在（比如用例运行崩溃没生成 profiling，或者压根没跑该用例）：使用 `try-except` 或 `os.path.exists` 判断，捕获到异常或文件不存在时直接留空跳过。
- 日志文件不存在：直接跳过整个 sheet 的精度分析。
- CSV 字段缺失：处理特殊情况，防止因缺少 `Avg Time(us)` 列报错。
