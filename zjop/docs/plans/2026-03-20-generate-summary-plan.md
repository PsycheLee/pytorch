# Generate Summary Excel Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Create a script to filter out noisy parameter columns from `tests_final.xlsx` and generate a clean `tests_summary.xlsx` file containing only the core identifiers and test results.

**Architecture:** A simple Python script `generate_summary.py` that iterates over all sheets in the Excel file, filters the `DataFrame` columns based on specific substring patterns, and writes the filtered data to a new Excel file using `pandas`.

**Tech Stack:** Python, Pandas

---

### Task 1: Create the Generator Script

**Files:**
- Create: `D:\codeRepo\pytorch\zjop\generate_summary.py`

**Step 1: Write the minimal implementation**

```python
import pandas as pd

INPUT_EXCEL = r'D:\codeRepo\pytorch\zjop\tests_final.xlsx'
OUTPUT_EXCEL = r'D:\codeRepo\pytorch\zjop\tests_summary.xlsx'

def generate_summary():
    xls = pd.ExcelFile(INPUT_EXCEL)
    sheet_data = {}
    
    for sheet_name in xls.sheet_names:
        print(f"Processing sheet: {sheet_name}")
        df = pd.read_excel(xls, sheet_name=sheet_name)
        
        # Filter columns
        cols_to_keep = []
        for col in df.columns:
            col_str = str(col)
            # Exclude parameter-related columns
            if col_str.startswith('input_') or col_str.startswith('arg_') or col_str == 'activation':
                continue
            cols_to_keep.append(col)
            
        filtered_df = df[cols_to_keep]
        sheet_data[sheet_name] = filtered_df
        
    print(f"Writing to {OUTPUT_EXCEL}...")
    with pd.ExcelWriter(OUTPUT_EXCEL, engine='openpyxl') as writer:
        for sheet_name, df in sheet_data.items():
            df.to_excel(writer, sheet_name=sheet_name, index=False)
            
    print("Summary generation complete!")

if __name__ == '__main__':
    generate_summary()
```

**Step 2: Commit**

```bash
git add D:\codeRepo\pytorch\zjop\generate_summary.py
git commit -m "feat: add generate_summary.py to filter excel columns"
```

### Task 2: Execute and Verify

**Files:**
- Run: `D:\codeRepo\pytorch\zjop\generate_summary.py`
- Output: `D:\codeRepo\pytorch\zjop\tests_summary.xlsx`

**Step 1: Run the script**
Run: `python D:\codeRepo\pytorch\zjop\generate_summary.py`

**Step 2: Verify columns are filtered**
Run: `python -c "import pandas as pd; df = pd.read_excel(r'D:\codeRepo\pytorch\zjop\tests_summary.xlsx', sheet_name='aten__addmm'); print(df.columns.tolist())"`
Expected output: A short list like `['source_model', 'count', 'spec', 'eager_perf_us', 'inductor_perf_us', 'result_status']`. No `input_` or `arg_` columns.

**Step 3: Commit final plan state**
```bash
git add docs/plans/2026-03-20-generate-summary-plan.md D:\codeRepo\pytorch\zjop\tests_summary.xlsx
git commit -m "chore: execute summary generation and output file"
```