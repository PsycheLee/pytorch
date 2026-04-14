#!/usr/bin/env python3
"""
Graph Partition 测试 — 8 卡轮转、进程隔离执行器

子进程 cwd=/tmp 避免源码目录循环导入，通过 bash 初始化 conda+CANN 环境。

用法：
  python run_graph_partition_tests.py                     # 默认 8 卡
  python run_graph_partition_tests.py --num-cards 4       # 指定卡数
  python run_graph_partition_tests.py --timeout 300       # 单例超时 (秒)
  python run_graph_partition_tests.py --parallel 8        # 最大并行子进程数
  python run_graph_partition_tests.py --filter symint     # 只跑名字含 symint 的用例
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from typing import List

# ---------------------------------------------------------------------------
# 环境配置
# ---------------------------------------------------------------------------

CONDA_PYTHON = "/home/luochao/miniconda3/envs/py310/bin/python3"
CONDA_PREFIX = "/home/luochao/miniconda3/envs/py310"
CANN_ENV_SCRIPT = os.path.expanduser("~/cann_env.sh")

TEST_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "test", "npu", "test_inductor_graph_partition.py",
)

# ---------------------------------------------------------------------------
# 所有用例列表：(ClassName, method_name)
# 注意：parametrized 用例由 instantiate_parametrized_tests 展开
# ---------------------------------------------------------------------------

ALL_TESTS = [
    # === TestGraphPartitionCodegen (13 个) ===
    ("TestGraphPartitionCodegen", "test_graph_partition_no_inputs"),
    ("TestGraphPartitionCodegen", "test_graph_partition_mutation_real_name"),
    ("TestGraphPartitionCodegen", "test_graph_partition_arange1"),
    ("TestGraphPartitionCodegen", "test_graph_partition_arange2"),
    ("TestGraphPartitionCodegen", "test_graph_partition_argmax"),
    ("TestGraphPartitionCodegen", "test_graph_partition_both_scalars"),
    ("TestGraphPartitionCodegen", "test_graph_partition_misaligned_input"),
    ("TestGraphPartitionCodegen", "test_graph_partition_constant_tensor1"),
    ("TestGraphPartitionCodegen", "test_graph_partition_constant_tensor2"),
    ("TestGraphPartitionCodegen", "test_graph_partition_scalar_inputs"),
    ("TestGraphPartitionCodegen", "test_graph_partition_unbacked_symint_as_output"),
    ("TestGraphPartitionCodegen", "test_graph_partition_refcount"),
    ("TestGraphPartitionCodegen", "test_graph_partition_pad_dynamic"),

    # === TestGraphPartitionNPU (46 个，含 parametrized 展开) ===
    # Basic
    ("TestGraphPartitionNPU", "test_graph_partition"),
    ("TestGraphPartitionNPU", "test_graph_partition_simple"),
    ("TestGraphPartitionNPU", "test_graph_partition_view_fallback"),
    ("TestGraphPartitionNPU", "test_graph_partition_log_message"),
    # CPU scalar
    ("TestGraphPartitionNPU", "test_graph_partition_cpu_scalar1"),
    ("TestGraphPartitionNPU", "test_graph_partition_cpu_scalar2"),
    ("TestGraphPartitionNPU", "test_graph_partition_cpu_scalar3"),
    ("TestGraphPartitionNPU", "test_graph_partition_cpu_scalar4"),
    ("TestGraphPartitionNPU", "test_graph_partition_cpu_scalar_mutation"),
    ("TestGraphPartitionNPU", "test_graph_partition_cpu_scalar_device_put"),
    ("TestGraphPartitionNPU", "test_graph_partition_cpu_scalar_multiple"),
    # Forward / backward
    ("TestGraphPartitionNPU", "test_graph_partition_forward_backward"),
    ("TestGraphPartitionNPU", "test_graph_partition_cpu_only"),
    ("TestGraphPartitionNPU", "test_graph_partition_forward_with_skipped_cudagraphed_backward"),
    ("TestGraphPartitionNPU", "test_graph_partition_forward_backward_not_called"),
    # reduce-overhead
    ("TestGraphPartitionNPU", "test_graph_partition_reduce_overhead_mode_effectiveness"),
    # Dynamic shapes
    ("TestGraphPartitionNPU", "test_graph_partition_dynamic_shapes"),
    ("TestGraphPartitionNPU", "test_graph_partition_cpu_op_and_dynamic_shapes"),
    # Symint
    ("TestGraphPartitionNPU", "test_graph_partition_symint"),
    ("TestGraphPartitionNPU", "test_graph_partition_symint_cat_backward"),
    ("TestGraphPartitionNPU", "test_graph_partition_symint_from_nested_indirect_indexing"),
    ("TestGraphPartitionNPU", "test_graph_partition_symint_from_mutation_index"),
    ("TestGraphPartitionNPU", "test_graph_partition_unbacked_symint"),
    ("TestGraphPartitionNPU", "test_graph_partition_dynamic_scalar_inputs"),
    ("TestGraphPartitionNPU", "test_graph_partition_item"),
    ("TestGraphPartitionNPU", "test_graph_partition_unbacked_symint_multi_output_layout"),
    # Misc
    ("TestGraphPartitionNPU", "test_graph_partition_foreach_op"),
    ("TestGraphPartitionNPU", "test_graph_partition_condition_op"),
    ("TestGraphPartitionNPU", "test_graph_partition_buffer_reuse"),
    ("TestGraphPartitionNPU", "test_graph_partition_fused_scheduler_node"),
    # Parametrized: kernel_reuse
    ("TestGraphPartitionNPU", "test_graph_partition_kernel_reuse_autotune_at_compile_time_True"),
    ("TestGraphPartitionNPU", "test_graph_partition_kernel_reuse_autotune_at_compile_time_False"),
    # CPU tensor symints
    ("TestGraphPartitionNPU", "test_graph_partition_cpu_tensor_symints"),
    # Reorder
    ("TestGraphPartitionNPU", "test_graph_partition_reorder_cpu_and_gpu"),
    ("TestGraphPartitionNPU", "test_graph_partition_reorder_cpu_and_gpu_interleave"),
    # Custom ops
    ("TestGraphPartitionNPU", "test_graph_partition_custom_op"),
    ("TestGraphPartitionNPU", "test_graph_partition_custom_op_mutation"),
    ("TestGraphPartitionNPU", "test_graph_partition_custom_op_mutation_with_cudagraph_unsafe"),
    ("TestGraphPartitionNPU", "test_graph_partition_custom_op_mutation_late_free"),
    ("TestGraphPartitionNPU", "test_graph_partition_custom_op_dynamoc_shapes"),
    ("TestGraphPartitionNPU", "test_graph_partition_custom_op_no_split"),
    ("TestGraphPartitionNPU", "test_graph_partition_custom_rule"),
    # Reorder with custom ops
    ("TestGraphPartitionNPU", "test_graph_partition_reorder_custom_op_with_no_dependency"),
    ("TestGraphPartitionNPU", "test_graph_partition_reorder_custom_op_with_no_dependency1"),
    # Memory plan reuse
    ("TestGraphPartitionNPU", "test_graph_partition_with_memory_plan_reuse"),
    # GC
    ("TestGraphPartitionNPU", "test_graph_partition_gc"),
]


@dataclass
class TestResult:
    cls_name: str
    method: str
    card_id: int
    status: str = "UNKNOWN"
    duration: float = 0.0
    returncode: int = -1
    stdout: str = ""
    stderr: str = ""
    failure_summary: str = ""


def _build_shell_cmd(cls_name, method, card_id, test_file):
    return (
        f"source {CANN_ENV_SCRIPT} && "
        f"export CONDA_PREFIX={CONDA_PREFIX} && "
        f"export LD_LIBRARY_PATH=$CONDA_PREFIX/lib:$LD_LIBRARY_PATH && "
        f"export ASCEND_RT_VISIBLE_DEVICES={card_id} && "
        f"export TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor_gp_card{card_id}_{method} && "
        f"export TORCH_LOGS='+cudagraphs' && "
        f"export TORCH_COMPILE_DEBUG=0 && "
        f"cd /tmp && "
        f"{CONDA_PYTHON} -u {test_file} {cls_name}.{method}"
    )


def run_single_test(cls_name, method, card_id, timeout, test_file):
    result = TestResult(cls_name=cls_name, method=method, card_id=card_id)
    shell_cmd = _build_shell_cmd(cls_name, method, card_id, test_file)

    t0 = time.time()
    try:
        proc = subprocess.run(
            ["bash", "-c", shell_cmd],
            capture_output=True, text=True, timeout=timeout,
        )
        result.duration = time.time() - t0
        result.returncode = proc.returncode
        result.stdout = proc.stdout[-4000:] if len(proc.stdout) > 4000 else proc.stdout
        result.stderr = proc.stderr[-8000:] if len(proc.stderr) > 8000 else proc.stderr

        if proc.returncode == 0:
            if "skipped" in proc.stderr.lower() or "SKIP" in proc.stdout:
                result.status = "SKIP"
            else:
                result.status = "PASS"
        else:
            result.status = "FAIL"
            result.failure_summary = _extract_failure(proc.stderr, proc.stdout)
    except subprocess.TimeoutExpired:
        result.duration = time.time() - t0
        result.status = "TIMEOUT"
        result.failure_summary = f"超时 ({timeout}s)"
    except Exception as e:
        result.duration = time.time() - t0
        result.status = "ERROR"
        result.failure_summary = str(e)[:500]
    return result


def _extract_failure(stderr, stdout):
    lines = []
    combined = stderr + "\n" + stdout
    for pattern in [
        r"(AssertionError.*)", r"(RuntimeError.*)",
        r"(torch\._dynamo\.exc\.\w+Error.*)", r"(torch\._inductor\.exc\.\w+Error.*)",
        r"(AttributeError.*)", r"(TypeError.*)", r"(NotImplementedError.*)",
        r"(KeyError.*)", r"(ValueError.*)", r"(ImportError.*)",
        r"(FAILED.*)", r"(ERROR.*test_graph_partition.*)",
    ]:
        for m in re.findall(pattern, combined)[-3:]:
            line = m.strip()[:300]
            if line and line not in lines:
                lines.append(line)
    if not lines:
        tail = [l.strip() for l in combined.strip().split("\n") if l.strip()]
        lines = tail[-5:]
    return "\n".join(lines[:8])


def main():
    parser = argparse.ArgumentParser(description="Graph Partition 8卡轮转测试")
    parser.add_argument("--num-cards", type=int, default=8)
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument("--filter", type=str, default="")
    parser.add_argument("--output", type=str, default="gp_test_results.json")
    parser.add_argument("--test-file", type=str, default=TEST_FILE)
    args = parser.parse_args()

    test_file = os.path.abspath(args.test_file)
    if not os.path.isfile(test_file):
        print(f"[ERROR] 测试文件不存在: {test_file}")
        sys.exit(1)

    tests = ALL_TESTS
    if args.filter:
        tests = [(c, m) for c, m in tests if args.filter.lower() in m.lower()]
    if not tests:
        print("[ERROR] 没有匹配的测试用例")
        sys.exit(1)

    assignments = [(c, m, i % args.num_cards) for i, (c, m) in enumerate(tests)]
    total = len(assignments)

    print("=" * 78)
    print(f"  Graph Partition 测试 — {args.num_cards} 卡轮转, {total} 个用例")
    print(f"  测试文件: {test_file}")
    print(f"  超时: {args.timeout}s  并行度: {args.parallel}")
    print("=" * 78)

    card_counts = defaultdict(int)
    for _, _, cid in assignments:
        card_counts[cid] += 1
    for cid in sorted(card_counts):
        print(f"  NPU:{cid}  ->  {card_counts[cid]} 个用例")
    print()

    results: List[TestResult] = []
    t_start = time.time()

    with ThreadPoolExecutor(max_workers=args.parallel) as executor:
        fmap = {
            executor.submit(run_single_test, c, m, cid, args.timeout, test_file): (c, m, cid)
            for c, m, cid in assignments
        }
        for i, fut in enumerate(as_completed(fmap), 1):
            r = fut.result()
            results.append(r)
            icon = {"PASS": "\033[32mPASS\033[0m", "FAIL": "\033[31mFAIL\033[0m",
                    "TIMEOUT": "\033[33mTIME\033[0m", "ERROR": "\033[35mERR \033[0m",
                    "SKIP": "\033[36mSKIP\033[0m"}.get(r.status, r.status)
            print(f"  [{i:>2}/{total}] NPU:{r.card_id} {icon}  {r.duration:6.1f}s  {r.cls_name}.{r.method}")
            if r.status in ("FAIL", "ERROR", "TIMEOUT") and r.failure_summary:
                print(f"           -> {r.failure_summary.split(chr(10))[0][:120]}")

    total_time = time.time() - t_start

    # 汇总
    by_status = defaultdict(list)
    by_class = defaultdict(list)
    for r in results:
        by_status[r.status].append(r)
        by_class[r.cls_name].append(r)

    print()
    print("=" * 78)
    print(f"  汇总报告  (总耗时 {total_time:.1f}s)")
    print("=" * 78)
    for s in ["PASS", "FAIL", "TIMEOUT", "ERROR", "SKIP"]:
        print(f"  {s:>7}: {len(by_status.get(s, []))}")
    print(f"  {'TOTAL':>7}: {total}")
    print()
    for cn in sorted(by_class):
        cr = by_class[cn]
        print(f"  {cn}: {sum(1 for r in cr if r.status=='PASS')} pass, "
              f"{sum(1 for r in cr if r.status in ('FAIL','ERROR','TIMEOUT'))} fail, "
              f"{sum(1 for r in cr if r.status=='SKIP')} skip")

    failed = [r for r in results if r.status in ("FAIL", "ERROR", "TIMEOUT")]
    if failed:
        print()
        print("-" * 78)
        print(f"  失败用例详情 ({len(failed)} 个)")
        print("-" * 78)

        reason_groups = defaultdict(list)
        for r in failed:
            key = r.failure_summary.split("\n")[0][:150] if r.failure_summary else "Unknown"
            reason_groups[key].append(r)

        for reason, group in sorted(reason_groups.items(), key=lambda x: -len(x[1])):
            print(f"\n  [{len(group)} 个用例] {reason}")
            for r in group:
                print(f"    - NPU:{r.card_id} {r.cls_name}.{r.method} ({r.duration:.1f}s)")

        print()
        print("-" * 78)
        print("  各用例完整错误输出")
        print("-" * 78)
        for r in failed:
            print(f"\n  >>> {r.cls_name}.{r.method}  [NPU:{r.card_id}, {r.status}, {r.duration:.1f}s]")
            print(f"  {'- ' * 35}")
            if r.failure_summary:
                for line in r.failure_summary.split("\n"):
                    print(f"    {line}")

    # JSON
    json_path = os.path.abspath(args.output)
    json_data = {
        "summary": {
            "total": total,
            "pass": len(by_status.get("PASS", [])),
            "fail": len(by_status.get("FAIL", [])),
            "timeout": len(by_status.get("TIMEOUT", [])),
            "error": len(by_status.get("ERROR", [])),
            "skip": len(by_status.get("SKIP", [])),
            "total_time": round(total_time, 2),
        },
        "results": [
            {
                "class": r.cls_name, "method": r.method, "card_id": r.card_id,
                "status": r.status, "duration": round(r.duration, 2),
                "returncode": r.returncode, "failure_summary": r.failure_summary,
                "stderr_tail": r.stderr[-2000:] if r.stderr else "",
                "stdout_tail": r.stdout[-1000:] if r.stdout else "",
            }
            for r in sorted(results, key=lambda x: (x.cls_name, x.method))
        ],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_data, f, indent=2, ensure_ascii=False)
    print(f"\n  JSON 结果已写入: {json_path}")

    if failed:
        print(f"\n  \033[31m{len(failed)} 个用例失败\033[0m")
        sys.exit(1)
    else:
        print(f"\n  \033[32m全部通过!\033[0m")
        sys.exit(0)


if __name__ == "__main__":
    main()
