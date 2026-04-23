#!/usr/bin/env python3
"""Update CSV with rerun results for cache-failed models"""
import csv
import re
import json
import sys

def extract_result_from_log(log_file):
    """Extract JSON result from log file"""
    with open(log_file, 'r') as f:
        content = f.read()

    # Find the JSON output
    match = re.search(r'"status":\s*"([^"]+)"[^}]*"log_path":\s*"([^"]*)"', content)
    if not match:
        # Try to find the full JSON output
        json_match = re.search(r'\{"status":\s*"([^"]+)"[^}]+\}', content, re.DOTALL)
        if json_match:
            # Parse the JSON
            try:
                # Find the complete JSON object
                start = content.find('{"status":')
                end = content.rfind('}') + 1
                json_str = content[start:end]
                # Fix the JSON format
                json_str = re.sub(r'"([^"]+)":\s*', r'"\1": ', json_str)
                data = json.loads(json_str)
                return data
            except:
                pass
    return None

def update_csv(csv_file, model_name, new_result):
    """Update CSV with new result for a specific model"""
    rows = []
    with open(csv_file, 'r', newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        headers = next(reader)
        rows.append(headers)

        for row in reader:
            if row[0] == model_name:
                # Replace with new result
                print(f"Updating {model_name} in CSV")
                # Extract key fields from new result
                status = new_result.get('status', 'PASS')
                log_path = new_result.get('log_path', '')
                perf = new_result.get('performance', {})
                eager = perf.get('eager', {})
                inductor = perf.get('inductor', {})
                precision = new_result.get('precision', {})

                # Build new row
                new_row = [
                    model_name,
                    'torchbench',
                    'inference',
                    'bf16',
                    status,
                    '',  # details
                    log_path,
                    precision.get('status', '') if precision else '',
                    str(precision.get('complex_output', False)) if precision else 'False',
                    precision.get('output_type', '') if precision else '',
                    precision.get('children', {}).get('pass_count', 0) if precision else 0,
                    precision.get('children', {}).get('fail_count', 0) if precision else 0,
                    precision.get('children', {}).get('total_count', 0) if precision else 0,
                    precision.get('aggregated', {}).get('metrics', {}).get('max_abs_diff', '') if precision else '',
                    precision.get('aggregated', {}).get('metrics', {}).get('mean_abs_diff', '') if precision else '',
                    precision.get('aggregated', {}).get('metrics', {}).get('max_rel_error', '') if precision else '',
                    precision.get('aggregated', {}).get('metrics', {}).get('mean_rel_error', '') if precision else '',
                    '',  # std_rel_error
                    precision.get('aggregated', {}).get('metrics', {}).get('cosine_sim', '') if precision else '',
                    '',  # tolerance_abs
                    '',  # effective_tolerance
                    '',  # use_larger_multiplier
                    eager.get('avg_time_ms', ''),
                    eager.get('throughput', ''),
                    inductor.get('compile_time', '') if inductor else '',
                    inductor.get('avg_time_ms', '') if inductor else '',
                    inductor.get('throughput', '') if inductor else '',
                    perf.get('speedup', ''),
                ]
                rows.append(new_row)
            else:
                rows.append(row)

    # Write back
    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    print(f"Updated {csv_file}")

if __name__ == '__main__':
    csv_file = sys.argv[1] if len(sys.argv) > 1 else '/home/huawei/h00925030/benchmark_results/20260421_rerun/npu_benchmark_bf16_triton_torchbenchtorchbench_bf16_triton_inference_202604230326.csv'

    # Update hf_BigBird
    bigbird_log = '/tmp/claude-0/-home-huawei-h00925030/10417302-9db6-4674-b1b7-860a6b2f3a45/tasks/b1c1zt4e4.output'
    result = extract_result_from_log(bigbird_log)
    if result:
        update_csv(csv_file, 'hf_BigBird', result)

    # Update hf_Reformer
    reformer_log = '/tmp/hf_Reformer_rerun.log'
    result = extract_result_from_log(reformer_log)
    if result:
        update_csv(csv_file, 'hf_Reformer', result)

    print("Done!")
