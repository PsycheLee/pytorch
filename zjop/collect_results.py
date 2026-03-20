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
    subdirs = [os.path.join(base_perf_dir, d) for d in os.listdir(base_perf_dir) 
               if os.path.isdir(os.path.join(base_perf_dir, d)) and d.startswith('triton_')]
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
            return float(df['Avg Time(us)'].sum())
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
        
    # Format can be: FAILED test_aten__addmm.py::test_aten__addmm[0-input_shape0...]
    # Or: test_aten__addmm.py::test_aten__addmm[0-input_shape0...] FAILED [  0%]
    failed_matches = re.finditer(r'(?:FAILED.*\[(\d+)-[^\]]+\])|(?:\[(\d+)-[^\]]+\]\s+FAILED)', content)
    for match in failed_matches:
        idx = match.group(1) or match.group(2)
        if idx is not None:
            results[int(idx)] = "FAILED"
        
    passed_matches = re.finditer(r'(?:PASSED.*\[(\d+)-[^\]]+\])|(?:\[(\d+)-[^\]]+\]\s+PASSED)', content)
    for match in passed_matches:
        idx = match.group(1) or match.group(2)
        if idx is not None:
            results[int(idx)] = "通过"
        
    # blocks[0] is everything before the first failure block
    # blocks[1] is idx, blocks[2] is the traceback for that idx, etc.
    # Pytest failure block header is typically: _ test_aten__addmm[0-input_shape0...] _
    blocks = re.split(r'_\s+test_[^\[\s]+\[(\d+)-', content)
    error_types = {}
    for i in range(1, len(blocks), 2):
        try:
            idx = int(blocks[i])
            traceback = blocks[i+1]
            if 'AssertionError' in traceback:
                error_types[idx] = "精度问题"
            else:
                error_types[idx] = "其他问题"
        except:
            pass
            
    # Update results with exact error types
    for idx, status in results.items():
        if status == "FAILED":
            results[idx] = error_types.get(idx, "其他问题")
            
    return results

def process_excel():
    xls = pd.ExcelFile(EXCEL_PATH)
    # Read all sheets into a dictionary of dataframes
    sheet_data = {}
    
    for sheet_name in xls.sheet_names:
        print(f"Processing sheet: {sheet_name}")
        df = pd.read_excel(xls, sheet_name=sheet_name)
        
        # Ensure columns exist
        for col in ['eager_perf_us', 'inductor_perf_us', 'result_status']:
            if col not in df.columns:
                df[col] = None
                
        # Parse log for this sheet
        safe_op_name = sheet_name.replace(':', '_')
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
                
        sheet_data[sheet_name] = df

    # Write all sheets back
    with pd.ExcelWriter(EXCEL_PATH, engine='openpyxl') as writer:
        for sheet_name, df in sheet_data.items():
            df.to_excel(writer, sheet_name=sheet_name, index=False)
            
    print("Done!")

if __name__ == '__main__':
    process_excel()