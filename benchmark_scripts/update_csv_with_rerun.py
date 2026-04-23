#!/usr/bin/env python3
"""Update CSV with rerun results for cache-failed models"""
import csv
import re
import json
import sys

def extract_full_result(log_file, model_name):
    """Extract full JSON result from log file"""
    with open(log_file, 'r') as f:
        content = f.read()

    for line in content.split('\n'):
        if '"status"' in line and ('PASS' in line or 'FAIL' in line):
            start = line.find('{"status":')
            if start >= 0:
                json_start = content.find('{"status":', start)
                depth = 0
                end = json_start
                in_string = False
                for i, c in enumerate(content[json_start:], json_start):
                    if c == '"' and (i == 0 or content[i-1] != '\\'):
                        in_string = not in_string
                    if not in_string:
                        if c == '{':
                            depth += 1
                        elif c == '}':
                            depth -= 1
                            if depth == 0:
                                end = i + 1
                                break

                json_str = content[json_start:end]
                json_str = json_str.replace('True', 'true').replace('False', 'false')
                try:
                    return json.loads(json_str)
                except Exception as e:
                    print(f"Parse error for {model_name}: {e}")
    return None

def result_to_row(model_name, result):
    """Convert result dict to CSV row"""
    status = result.get('status', 'PASS')
    log_path = result.get('log_path', '')
    perf = result.get('performance', {})
    eager = perf.get('eager', {})
    inductor = perf.get('inductor', {})
    precision = result.get('precision', {})

    # Get precision metrics
    prec_status = precision.get('status', '') if precision else ''
    complex_output = str(precision.get('complex_output', False)) if precision else 'False'
    output_type = precision.get('output_type', '') if precision else ''

    # Get aggregated metrics
    agg = precision.get('aggregated', {}) if precision else {}
    metrics = agg.get('aggregated_metrics', {}) if agg else {}

    # Get children info
    children = precision.get('children', {}) if precision else {}

    return [
        model_name,
        'torchbench',
        'inference',
        'bf16',
        status,
        '',  # details
        log_path,
        prec_status,
        complex_output,
        output_type,
        children.get('pass_count', 0) if children else 0,
        children.get('fail_count', 0) if children else 0,
        children.get('total_count', 0) if children else 0,
        metrics.get('max_abs_diff', '') if metrics else '',
        metrics.get('mean_abs_diff', '') if metrics else '',
        metrics.get('max_rel_error', '') if metrics else '',
        metrics.get('mean_rel_error', '') if metrics else '',
        '',  # std_rel_error
        metrics.get('cosine_sim', '') if metrics else '',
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

def update_csv(csv_file, model_results):
    """Update CSV with new results"""
    # Increase field size limit for large compile_time fields
    csv.field_size_limit(10 * 1024 * 1024)  # 10MB limit

    rows = []
    with open(csv_file, 'r', newline='', encoding='utf-8') as f:
        reader = csv.reader(f)
        headers = next(reader)
        rows.append(headers)

        for row in reader:
            model = row[0]
            if model in model_results:
                print(f"Updating {model} in CSV")
                new_row = result_to_row(model, model_results[model])
                rows.append(new_row)
            else:
                rows.append(row)

    with open(csv_file, 'w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerows(rows)

    print(f"Updated {csv_file}")

if __name__ == '__main__':
    csv_file = '/home/huawei/h00925030/benchmark_results/20260421_rerun/npu_benchmark_bf16_triton_torchbenchtorchbench_bf16_triton_inference_202604230326.csv'

    # Extract rerun results
    bigbird_result = extract_full_result(
        '/tmp/claude-0/-home-huawei-h00925030/10417302-9db6-4674-b1b7-860a6b2f3a45/tasks/b1c1zt4e4.output',
        'hf_BigBird'
    )
    reformer_result = extract_full_result('/tmp/hf_Reformer_rerun.log', 'hf_Reformer')

    model_results = {}
    if bigbird_result:
        model_results['hf_BigBird'] = bigbird_result
    if reformer_result:
        model_results['hf_Reformer'] = reformer_result

    if model_results:
        update_csv(csv_file, model_results)
        print(f"Updated {len(model_results)} models")
    else:
        print("No results to update")
