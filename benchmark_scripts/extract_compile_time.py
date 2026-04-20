#!/usr/bin/env python3
"""Extract _compile.compile_inner time from CSV and add as new column."""
import csv
import re
import sys

def extract_compile_inner_time(compile_time_str):
    """Extract _compile.compile_inner time from compile_time string and sum if multiple."""
    if not compile_time_str or compile_time_str == '':
        return ''

    # Find all _compile.compile_inner lines and extract values
    # Example: _compile.compile_inner                       53.1838
    pattern = r'_compile\.compile_inner\s+([\d,\s.]+)'
    matches = re.findall(pattern, compile_time_str)

    if not matches:
        return ''

    # Sum all values from all matches
    total = 0.0
    for match in matches:
        # Split by comma and sum
        values = [float(v.strip()) for v in match.split(',') if v.strip()]
        total += sum(values)

    return f'{total:.4f}'

def main():
    input_file = sys.argv[1] if len(sys.argv) > 1 else '/home/huawei/h00925030/benchmark_scripts/results/npu_benchmark_resultstorchbench_fp32_mlir_inference_20260417.csv'
    output_file = input_file.replace('.csv', '_with_compile_inner.csv')

    with open(input_file, 'r', newline='', encoding='utf-8') as infile:
        reader = csv.DictReader(infile)
        fieldnames = reader.fieldnames + ['compile_inner_time']

        with open(output_file, 'w', newline='', encoding='utf-8') as outfile:
            writer = csv.DictWriter(outfile, fieldnames=fieldnames)
            writer.writeheader()

            for row in reader:
                compile_time_str = row.get('inductor_compile_time', '')
                row['compile_inner_time'] = extract_compile_inner_time(compile_time_str)
                writer.writerow(row)

    print(f"Done! Output saved to: {output_file}")

if __name__ == "__main__":
    main()
