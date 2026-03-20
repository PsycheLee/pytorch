# Generate Final Test Status Excel Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Create a script to extract test inputs and results from `tests_final.xlsx` and `tests_summary.xlsx` and populate them into `测试情况.xlsx` following a specific mapping logic.

**Architecture:** A Python script `fill_test_status.py` using `pandas` to read the source data, iterate through each test case across all operators, construct the final rows in a new list, and append/write them back to the `测试情况.xlsx` file without destroying its headers.

**Tech Stack:** Python, Pandas

---

### Task 1: Create the Excel Filler Script

**Files:**
- Create: `D:\codeRepo\pytorch\zjop\fill_test_status.py`

**Step 1: Write the minimal implementation**

```python
import pandas as pd
import numpy as np

FINAL_EXCEL = r'D:\codeRepo\pytorch\zjop\tests_final.xlsx'
SUMMARY_EXCEL = r'D:\codeRepo\pytorch\zjop\tests_summary.xlsx'
TARGET_EXCEL = r'D:\codeRepo\pytorch\zjop\测试情况.xlsx'

def get_input_string(row):
    """Combine all input-related columns into a single string."""
    parts = []
    for col in row.index:
        col_str = str(col)
        if 'shape' in col_str or 'dtype' in col_str or 'arg_' in col_str or col_str == 'activation':
            val = row[col]
            if pd.notna(val) and str(val).strip() != '':
                parts.append(f"{col}={val}")
    return " | ".join(parts)

def fill_status():
    # Load source data
    xls_final = pd.ExcelFile(FINAL_EXCEL)
    xls_summary = pd.ExcelFile(SUMMARY_EXCEL)
    
    # Load target template
    try:
        df_target = pd.read_excel(TARGET_EXCEL)
    except Exception as e:
        print(f"Error reading {TARGET_EXCEL}: {e}")
        return
        
    columns = df_target.columns.tolist()
    
    # We will build a new dataframe to replace the existing one, 
    # preserving the headers.
    new_rows = []
    
    # Optional: if you want to keep the very first row (the one with add_mm and user instructions)
    # you could append it, but the user requested "每一个测试用例一行", so we will just generate all rows dynamically.
    
    for sheet_name in xls_final.sheet_names:
        if sheet_name not in xls_summary.sheet_names:
            continue
            
        df_f = pd.read_excel(xls_final, sheet_name=sheet_name)
        df_s = pd.read_excel(xls_summary, sheet_name=sheet_name)
        
        # Strip aten__ prefix for display
        op_display_name = sheet_name.replace('aten__', '')
        if op_display_name == 'copy_':
            op_display_name = 'copy' # as seen in template
            
        for idx in range(len(df_f)):
            row_f = df_f.iloc[idx]
            if idx < len(df_s):
                row_s = df_s.iloc[idx]
            else:
                continue
                
            input_str = get_input_string(row_f)
            status = str(row_s.get('result_status', ''))
            perf = row_s.get('inductor_perf_us', np.nan)
            
            # Map accuracy
            accuracy_val = "通过"
            if "精度问题" in status:
                accuracy_val = status
            elif "编译报错" in status or "RuntimeError" in status:
                accuracy_val = "通过" # As requested: no precision issue -> 通过
            elif status != "通过":
                accuracy_val = status # Fallback for unknown
                
            # Map component
            component_val = ""
            if "Catlass编译报错" in status:
                component_val = "catlass"
            elif "精度问题" in status or "编译报错" in status or "RuntimeError" in status:
                component_val = "NPU IR"
                
            new_row = {col: np.nan for col in columns}
            new_row['测试类'] = 'inductor-aten算子' # Default from template
            new_row['测试例'] = op_display_name
            new_row['入参、shape等'] = input_str
            new_row['当前版本能力（精度）'] = accuracy_val
            new_row['问题组件'] = component_val
            new_row['当前版本能力（性能）'] = perf
            
            new_rows.append(new_row)
            
    df_new = pd.DataFrame(new_rows, columns=columns)
    
    # Save back to the target excel
    df_new.to_excel(TARGET_EXCEL, index=False)
    print("Test status successfully filled!")

if __name__ == '__main__':
    fill_status()
```

**Step 2: Commit**

```bash
git add D:\codeRepo\pytorch\zjop\fill_test_status.py
git commit -m "feat: add script to fill test status excel"
```

### Task 2: Execute and Verify

**Files:**
- Run: `D:\codeRepo\pytorch\zjop\fill_test_status.py`
- Verify: `D:\codeRepo\pytorch\zjop\测试情况.xlsx`

**Step 1: Run the script**
Run: `python D:\codeRepo\pytorch\zjop\fill_test_status.py`

**Step 2: Verify the output**
Run: `python -c "import pandas as pd; df = pd.read_excel(r'D:\codeRepo\pytorch\zjop\测试情况.xlsx'); print(df[['测试例', '当前版本能力（精度）', '问题组件']].head(10))"`
Expected output: Rows corresponding to `add_mm`, with accuracy mapped to "通过" or "精度问题: ...", and components mapped correctly.

**Step 3: Commit final state**
```bash
git add docs/plans/2026-03-20-test-status-excel-plan.md
git commit -m "chore: execute test status population"
```