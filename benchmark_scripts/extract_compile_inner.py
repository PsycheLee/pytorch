#!/usr/bin/env python3
"""
Extract _compile.compile_inner from NPU benchmark CSV files.

Usage:
    python extract_compile_inner.py <input_csv> [input_csv2 ...]

For each input CSV, creates <original_filename>_with_compile_inner.csv
with compile_inner_time added as the last column.
"""

import re
import sys
import os


def process_csv(input_file, output_file):
    """Extract compile_inner_time from CSV and add as new column."""
    with open(input_file, 'r', encoding='utf-8') as f:
        content = f.read()

    # Determine suite from filename
    if 'timm' in input_file:
        suite = 'timm'
    else:
        suite = 'torchbench'

    mode = 'inference'
    dtype = 'fp32' if 'fp32' in input_file else 'bf16'

    # Model pattern
    model_pattern = re.compile(rf'^([A-Za-z][A-Za-z0-9_]*),{suite},{mode},{dtype}')

    # Split into records
    records = []
    current_record = []
    lines = content.split('\n')

    for line in lines:
        if model_pattern.match(line):
            if current_record:
                records.append(current_record)
            current_record = [line]
        else:
            if current_record:
                current_record.append(line)

    if current_record:
        records.append(current_record)

    print(f"Found {len(records)} records in {input_file}")

    # Build output
    output_lines = []
    header = "model,suite,mode,dtype,status,details,log_path,precision_status,complex_output,output_type,children_pass_count,children_fail_count,children_total_count,max_abs_diff,mean_abs_diff,max_rel_error,mean_rel_error,std_rel_error,cosine_sim,tolerance_abs,effective_tolerance,use_larger_multiplier,eager_avg_time_ms,eager_throughput,inductor_compile_time,inductor_avg_time_ms,inductor_throughput,speedup,compile_inner_time"
    output_lines.append(header)

    results = []
    for record in records:
        if not record:
            continue

        # Extract all compile_inner values from the record and sum them
        full_text = '\n'.join(record)

        # Check if this record has compilation metrics
        if 'TorchDynamo compilation metrics' not in full_text:
            compile_inner_total = ""
        else:
            compile_inner_total = 0.0
            found = False
            for line in record:
                if '_compile.compile_inner' in line:
                    found = True
                    match = re.search(r'_compile\.compile_inner\s+(.+)', line)
                    if match:
                        values_str = match.group(1)
                        nums = re.findall(r'([\d.]+)', values_str)
                        for n in nums:
                            try:
                                compile_inner_total += float(n)
                            except:
                                pass

            if not found:
                compile_inner_total = ""

        # Add compile_inner_time at the end of the last line of the record
        last_line_idx = len(record) - 1
        last_line = record[last_line_idx]
        record[last_line_idx] = last_line + "," + str(compile_inner_total)

        output_lines.extend(record)

        if record:
            first_line = record[0]
            parts = first_line.split(',')
            model = parts[0]
            results.append((model, compile_inner_total))

    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(output_lines))

    print(f"Saved to {output_file}")
    return results


def main():
    if len(sys.argv) < 2:
        print("Usage: python extract_compile_inner.py <input_csv> [input_csv2 ...]")
        print("Example: python extract_compile_inner.py results/npu_benchmark_fp32_triton.csv")
        sys.exit(1)

    all_results = []

    for input_file in sys.argv[1:]:
        if not os.path.exists(input_file):
            print(f"Warning: {input_file} not found, skipping...")
            continue

        # Generate output filename
        dir_name = os.path.dirname(input_file)
        base_name = os.path.basename(input_file)
        name, ext = os.path.splitext(base_name)
        output_file = os.path.join(dir_name, f"{name}_with_compile_inner{ext}")

        results = process_csv(input_file, output_file)
        all_results.extend(results)

    # Summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)

    valid_results = [(m, t) for m, t in all_results if t != "" and t != 0.0]
    if valid_results:
        values = [t for _, t in valid_results]
        print(f"Total models with compile_inner: {len(valid_results)}")
        print(f"Total compile_inner time: {sum(values):.2f}s")
        print(f"Average: {sum(values)/len(values):.2f}s")
        print(f"Min: {min(values):.4f}s")
        print(f"Max: {max(values):.2f}s")
    else:
        print("No models with compile_inner data found.")


if __name__ == "__main__":
    main()
