# Collect Profiling Results Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Build a script to extract Eager/Inductor NPU performance and test accuracy states from profiling/log files, and write them back into the `tests_final.xlsx` Excel file.

**Architecture:** A standalone Python script `collect_results.py` using `pandas` to read/write Excel, `os` and `glob` to find the latest profiling directories, and regular expressions to parse pytest logs.

**Tech Stack:** Python, Pandas, Regular Expressions

---

### Task 1: Create the Main Script Skeleton

**Files:**
- Create: `D:\codeRepo\pytorch\zjop\collect_results.py`

**Step 1: Write the minimal implementation**

```python
import os
import glob
import pandas as pd
import re

EXCEL_PATH = r'D:\codeRepo\pytorch\zjop\tests_final.xlsx'
BASE_DIR = r'D:\codeRepo\pytorch\zjop\zjop'

def get_latest_perf_dir(base_perf_dir):
    """Find the latest triton_* directory inside the given prof_eager_idx / prof_inductor_idx dir."""
    if not os.path.exists(base_perf_dir):
        return None
    subdirs = [os.path.join(base_perf_dir, d) for d in os.listdir(base_perf_dir) if os.path.isdir(os.path.join(base_perf_dir, d)) and d.startswith('triton_')]
    if not subdirs:
        return None
    latest_dir = max(subdirs, key=os.path.getmtime)
    return latest_dir

def get_perf_time(perf_dir):
    """Read op_statistic.csv and sum the Avg Time(us) column."""
    if not perf_dir:
        return None
    csv_path = os.path.join(perf_dir, 'ASCEND_PROFILER_OUTPUT', 'op_statistic.csv')
    if not os.path.exists(csv_path):
        return None
    try:
        df = pd.read_csv(csv_path)
        if 'Avg Time(us)' in df.columns:
            return df['Avg Time(us)'].sum()
    except Exception as e:
        print(f"Error reading {csv_path}: {e}")
    return None

def parse_test_log(log_path):
    """Parse the run_*.txt log and return a dict of {case_idx: result_status}."""
    results = {}
    if not os.path.exists(log_path):
        return results
        
    with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
        content = f.read()
        
    # Find all FAILED cases in the short test summary
    # Format: FAILED test_aten__addmm.py::test_aten__addmm[0-input_shape0...]
    failed_matches = re.finditer(r'FAILED\s+[^\[]+\[(\d+)-', content)
    for match in failed_matches:
        idx = int(match.group(1))
        results[idx] = "FAILED"
        
    # Find all PASSED cases
    passed_matches = re.finditer(r'PASSED\s+[^\[]+\[(\d+)-', content)
    for match in passed_matches:
        idx = int(match.group(1))
        results[idx] = "通过"
        
    # For FAILED cases, check if AssertionError exists in the log.
    # A simple heuristic: if 'AssertionError' is anywhere in the traceback for that case.
    # To be precise, we could check if AssertionError is in the whole log and assume precision issue if it is,
    # but let's try to search the specific block or just check if AssertionError is present.
    # Given the complexity of pytest logs, if a case is FAILED and we see AssertionError in the log, 
    # we can map it to 精度问题 for simplicity, otherwise 其他问题.
    # A better approach: split by `___ test_... ___`
    
    blocks = re.split(r'____+ test_[^\s]+\[(\d+)-', content)
    # blocks[0] is everything before the first failure block
    # blocks[1] is idx, blocks[2] is the traceback for that idx, etc.
    error_types = {}
    for i in range(1, len(blocks), 2):
        idx = int(blocks[i])
        traceback = blocks[i+1]
        if 'AssertionError' in traceback:
            error_types[idx] = "精度问题"
        else:
            error_types[idx] = "其他问题"
            
    # Update results with exact error types
    for idx, status in results.items():
        if status == "FAILED":
            results[idx] = error_types.get(idx, "其他问题")
            
    return results

def process_excel():
    xls = pd.ExcelFile(EXCEL_PATH)
    writer = pd.ExcelWriter(EXCEL_PATH, engine='openpyxl', mode='a', if_sheet_exists='replace')
    
    for sheet_name in xls.sheet_names:
        print(f"Processing sheet: {sheet_name}")
        df = pd.read_excel(xls, sheet_name=sheet_name)
        
        # Ensure columns exist
        for col in ['eager_perf_us', 'inductor_perf_us', 'result_status']:
            if col not in df.columns:
                df[col] = None
                
        # Parse log for this sheet
        op_name = sheet_name
        # clean op_name for path (e.g. replace ':' with '_')
        safe_op_name = op_name.replace(':', '_')
        log_path = os.path.join(BASE_DIR, safe_op_name, f'run_{safe_op_name.replace("aten__", "")}.txt')
        # sometimes log is named differently, let's just look for run_*.txt in the dir
        op_dir = os.path.join(BASE_DIR, safe_op_name)
        log_files = glob.glob(os.path.join(op_dir, 'run_*.txt'))
        log_results = parse_test_log(log_files[0]) if log_files else {}
        
        for idx, row in df.iterrows():
            # 1. Get Eager Perf
            eager_dir = os.path.join(op_dir, f'prof_eager_{idx}')
            latest_eager = get_latest_perf_dir(eager_dir)
            eager_time = get_perf_time(latest_eager)
            if eager_time is not None:
                df.at[idx, 'eager_perf_us'] = eager_time
                
            # 2. Get Inductor Perf
            inductor_dir = os.path.join(op_dir, f'prof_inductor_{idx}')
            latest_inductor = get_latest_perf_dir(inductor_dir)
            inductor_time = get_perf_time(latest_inductor)
            if inductor_time is not None:
                df.at[idx, 'inductor_perf_us'] = inductor_time
                
            # 3. Get Result Status
            if idx in log_results:
                df.at[idx, 'result_status'] = log_results[idx]
                
        df.to_excel(writer, sheet_name=sheet_name, index=False)
        
    writer.close()
    print("Done!")

if __name__ == '__main__':
    process_excel()
```

**Step 2: Commit**

```bash
git add D:\codeRepo\pytorch\zjop\collect_results.py
git commit -m "feat: add collect_results.py implementation"
```

### Task 2: Execute the Script and Verify Results

**Files:**
- Run: `D:\codeRepo\pytorch\zjop\collect_results.py`
- Verify: `D:\codeRepo\pytorch\zjop\tests_final.xlsx`

**Step 1: Run the script**
Run: `python D:\codeRepo\pytorch\zjop\collect_results.py`

**Step 2: Verify data extraction**
Run: `python -c "import pandas as pd; df = pd.read_excel(r'D:\codeRepo\pytorch\zjop\tests_final.xlsx', sheet_name='aten__addmm'); print(df[['eager_perf_us', 'inductor_perf_us', 'result_status']].head())"`
Expected: Output showing numerical values for performance and text statuses.

**Step 3: Commit final state**
```bash
git add docs/plans/2026-03-20-collect-results-plan.md D:\codeRepo\pytorch\zjop\tests_final.xlsx
git commit -m "chore: execute result collection and update excel"
```