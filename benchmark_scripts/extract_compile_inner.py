#!/usr/bin/env python3
"""
Extract _compile.compile_inner from NPU benchmark CSV files.

Usage:
    python extract_compile_inner.py <input_csv> [input_csv2 ...]

For each input CSV, creates <original_filename>_with_compile_inner.csv
with compile_inner_time added as the last column.
"""

import csv
import re
import sys
import os


def process_csv(input_file, output_file):
    """Extract compile_inner_time from CSV and add as new column."""
    # Increase field size limit for large compile_time fields
    csv.field_size_limit(10 * 1024 * 1024)

    # Read original CSV
    with open(input_file, 'r', newline='', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        original_fieldnames = reader.fieldnames
        rows = list(reader)

    print(f"Found {len(rows)} records in {input_file}")

    # Add new column
    new_fieldnames = list(original_fieldnames) + ['compile_inner_time']

    results = []
    for row in rows:
        model = row['model']

        # Get inductor_compile_time field
        compile_time = row.get('inductor_compile_time', '')

        # Check if this record has compilation metrics
        if not compile_time or 'TorchDynamo compilation metrics' not in compile_time:
            compile_inner_total = ""
        else:
            compile_inner_total = 0.0
            found = False
            for line in compile_time.split('\n'):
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

        row['compile_inner_time'] = compile_inner_total
        results.append((model, compile_inner_total))

    # Write output CSV
    with open(output_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=new_fieldnames)
        writer.writeheader()
        writer.writerows(rows)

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

    # Auto-convert to XLSX
    print("\nConverting to XLSX...")
    try:
        import pandas as pd
        for input_file in sys.argv[1:]:
            if not os.path.exists(input_file):
                continue
            dir_name = os.path.dirname(input_file)
            base_name = os.path.basename(input_file)
            name, ext = os.path.splitext(base_name)
            xlsx_file = os.path.join(dir_name, f"{name}_with_compile_inner.xlsx")
            if os.path.exists(input_file.replace('.csv', '_with_compile_inner.csv')):
                df = pd.read_csv(input_file.replace('.csv', '_with_compile_inner.csv'))
                df.to_excel(xlsx_file, index=False)
                print(f"  Saved: {os.path.basename(xlsx_file)}")
    except Exception as e:
        print(f"  XLSX conversion skipped: {e}")


if __name__ == "__main__":
    main()
