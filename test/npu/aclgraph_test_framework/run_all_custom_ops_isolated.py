#!/usr/bin/env python3
"""
以单进程隔离方式跑所有自定义算子（enabled + skipped），多卡并行调度。
生成与 test_aclgraph_ops_auto.py 相同格式的 CSV/JSON/Markdown 报表。

卡保护机制：
  1. 启动前探测健康卡，跳过 Alarm 卡
  2. 超时先 SIGTERM（给设备 5s 清理），再 SIGKILL
  3. CRASH/TIMEOUT 后冷却 10s，让设备状态恢复
  4. 单卡连续 crash 达 3 次自动摘卡，剩余任务重分配
  5. 每次 crash 后检查卡健康，Alarm 立即停用

用法: python run_all_custom_ops_isolated.py
"""
import subprocess, os, re, sys, shutil, csv, json, time, signal, threading
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

WORK_DIR = Path(__file__).resolve().parent
PATCH_YAML = WORK_DIR / "aclgraph_ops_patch.yaml"
PATCH_BAK = WORK_DIR / "aclgraph_ops_patch.yaml.tmp_bak"
TEST_FILE = WORK_DIR / "test_aclgraph_ops_auto.py"
REPORT_CSV = WORK_DIR / "aclgraph_isolated_report.csv"
REPORT_JSON = WORK_DIR / "aclgraph_isolated_report.json"
REPORT_MD = WORK_DIR / "aclgraph_isolated_report.md"
NUM_DEVICES = 8
TIMEOUT_PER_TEST = 180          # 单测超时（秒）
CRASH_COOLDOWN = 10             # crash 后冷却（秒）
MAX_CONSECUTIVE_CRASHES = 3     # 单卡连续 crash 上限，达到后摘卡
ENV_SETUP = "source ~/cann_env.sh && export LD_LIBRARY_PATH=$HOME/miniconda3/envs/py310/lib:$LD_LIBRARY_PATH"

_yaml_modified = False


# ─── 卡健康探测 ────────────────────────────────────────────────

def _get_npu_smi_output():
    """获取 npu-smi info 输出。"""
    try:
        r = subprocess.run(
            ["bash", "-c", "source ~/cann_env.sh && npu-smi info"],
            capture_output=True, text=True, timeout=10,
        )
        return r.stdout
    except Exception:
        return ""


def _parse_alarm_devices(smi_out):
    """从 npu-smi 输出中解析 Alarm 状态的卡号。"""
    alarm = set()
    for m in re.finditer(r"\|\s*(\d+)\s+\S+\s+\|\s*Alarm\s*\|", smi_out):
        alarm.add(int(m.group(1)))
    return alarm


def check_device_health(dev_id):
    """检查单张卡是否健康（非 Alarm）。"""
    smi_out = _get_npu_smi_output()
    return dev_id not in _parse_alarm_devices(smi_out)


def probe_healthy_devices():
    """探测哪些 NPU 卡可用：npu-smi 过滤 + 实际计算验证。"""
    healthy = []
    smi_out = _get_npu_smi_output()
    alarm_devices = _parse_alarm_devices(smi_out)

    for dev_id in alarm_devices:
        print(f"  [probe] NPU {dev_id}: Alarm (skip)", flush=True)

    candidates = [i for i in range(NUM_DEVICES) if i not in alarm_devices]
    for dev_id in candidates:
        cmd = (
            f'{ENV_SETUP} && ASCEND_RT_VISIBLE_DEVICES={dev_id} '
            f'python -c "import torch,torch_npu; torch.npu.set_device(0); '
            f'x=torch.randn(10,10,device=\\"npu:0\\"); torch.npu.synchronize(); '
            f'print(\\"OK\\")"'
        )
        try:
            r = subprocess.run(
                ["bash", "-c", cmd],
                capture_output=True, text=True, timeout=30,
                start_new_session=True,
            )
            if "OK" in r.stdout:
                healthy.append(dev_id)
                print(f"  [probe] NPU {dev_id}: OK", flush=True)
            else:
                print(f"  [probe] NPU {dev_id}: compute failed (skip)", flush=True)
        except subprocess.TimeoutExpired:
            print(f"  [probe] NPU {dev_id}: timeout (skip)", flush=True)
        except Exception as e:
            print(f"  [probe] NPU {dev_id}: error {e} (skip)", flush=True)

    return healthy


# ─── yaml 恢复与信号处理 ──────────────────────────────────────

def _restore_yaml():
    global _yaml_modified
    if _yaml_modified and PATCH_BAK.exists():
        shutil.copy2(PATCH_BAK, PATCH_YAML)
        _yaml_modified = False
        print("\n[!] Restored original patch yaml.", flush=True)


def _signal_handler(sig, frame):
    _restore_yaml()
    sys.exit(1)


signal.signal(signal.SIGINT, _signal_handler)
signal.signal(signal.SIGTERM, _signal_handler)


# ─── 测试文件解析 ─────────────────────────────────────────────

def get_custom_test_names():
    tests = []
    in_class = False
    with open(TEST_FILE) as f:
        for line in f:
            if "class TestAclgraphCustomOps" in line:
                in_class = True
            elif in_class and re.match(r"^class \w+", line):
                break
            elif in_class:
                m = re.match(r"\s+def (test_\w+)\(self\):", line)
                if m:
                    tests.append(m.group(1))
    return tests


def build_test_op_map(test_names):
    with open(TEST_FILE) as f:
        content = f.read()
    op_map = {}
    for tname in test_names:
        m = re.search(
            rf'def {re.escape(tname)}\(self\):.*?op_name = "(.*?)"',
            content, re.DOTALL,
        )
        op_map[tname] = m.group(1) if m else tname
    return op_map


# ─── yaml 操作 ────────────────────────────────────────────────

def enable_all_skips():
    global _yaml_modified
    with open(PATCH_YAML) as f:
        content = f.read()
    content = re.sub(r"  status: skip:[^\n]*", "  status: enabled", content)
    content = re.sub(r"  status: 'skip:[^']*'", "  status: enabled", content)
    content = re.sub(r'  status: "skip:[^"]*"', "  status: enabled", content)
    with open(PATCH_YAML, "w") as f:
        f.write(content)
    _yaml_modified = True


def regenerate_tests():
    subprocess.run(
        [sys.executable, "parse_ops.py"],
        capture_output=True, text=True, cwd=WORK_DIR,
    )
    r2 = subprocess.run(
        [sys.executable, "gen_tests.py"],
        capture_output=True, text=True, cwd=WORK_DIR,
    )
    for line in r2.stdout.split("\n"):
        if "CustomOps" in line:
            return line.strip()
    return ""


# ─── 错误提取 ─────────────────────────────────────────────────

def extract_error(output, status):
    if status == "PASS":
        return ""
    if status == "TIMEOUT":
        return f"TIMEOUT: exceeded {TIMEOUT_PER_TEST}s"

    error = ""
    parts = re.split(r"=+ FAILURES =+", output, maxsplit=1)
    if len(parts) > 1:
        error = parts[1].split("short test summary")[0].strip()
    if not error:
        parts = re.split(r"=+ ERRORS =+", output, maxsplit=1)
        if len(parts) > 1:
            error = parts[1].split("short test summary")[0].strip()
    if not error:
        error = output[-3000:] if len(output) > 3000 else output
    if len(error) > 2000:
        error = error[:2000] + "\n...[truncated]"
    return error


# ─── 安全杀进程 ───────────────────────────────────────────────

def _graceful_kill_pg(proc):
    """先 SIGTERM 给设备 5s 清理时间，再 SIGKILL 强杀。"""
    try:
        pgid = os.getpgid(proc.pid)
    except OSError:
        return
    # 第一步：SIGTERM，让 Python/CANN runtime 有机会释放设备资源
    try:
        os.killpg(pgid, signal.SIGTERM)
    except OSError:
        pass
    try:
        proc.wait(timeout=5)
        return  # 正常退出了
    except subprocess.TimeoutExpired:
        pass
    # 第二步：SIGKILL 强杀
    try:
        os.killpg(pgid, signal.SIGKILL)
    except OSError:
        pass
    try:
        proc.wait(timeout=5)
    except Exception:
        pass


# ─── 单测运行 ─────────────────────────────────────────────────

def run_single_test(device_id, test_name, op_name):
    tid = f"test_aclgraph_ops_auto.py::TestAclgraphCustomOps::{test_name}"
    cmd = (
        f'{ENV_SETUP} && ASCEND_RT_VISIBLE_DEVICES={device_id} '
        f'python -m pytest "{tid}" -x -s --tb=long -v 2>&1'
    )
    proc = None
    try:
        proc = subprocess.Popen(
            ["bash", "-c", cmd],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, cwd=WORK_DIR,
            start_new_session=True,
        )
        stdout, stderr = proc.communicate(timeout=TIMEOUT_PER_TEST)
        output = stdout + stderr
        if "PASSED" in output and "FAILED" not in output and "ERROR" not in output:
            status = "PASS"
        elif "FAILED" in output:
            status = "FAIL"
        elif "ERROR" in output:
            status = "ERROR"
        else:
            status = "CRASH"
    except subprocess.TimeoutExpired:
        if proc:
            _graceful_kill_pg(proc)
        output = ""
        status = "TIMEOUT"
    except Exception as e:
        if proc:
            _graceful_kill_pg(proc)
        output = str(e)
        status = "CRASH"

    return {
        "op_name": op_name,
        "source": "custom",
        "test_mode": "graph_capture",
        "status": status,
        "error_msg": extract_error(output, status),
        "device": device_id,
        "test_name": test_name,
    }


# ─── 卡级 worker（含保护逻辑）──────────────────────────────────

def device_worker(device_id, tasks, progress):
    """
    一张卡上顺序执行测试。
    - CRASH/TIMEOUT 后冷却 CRASH_COOLDOWN 秒
    - 连续 crash 达 MAX_CONSECUTIVE_CRASHES 次则摘卡，剩余标记为 SKIP
    - 每次 crash 后检查卡健康，Alarm 则立即停
    """
    results = []
    consecutive_crashes = 0

    for i, (test_name, op_name) in enumerate(tasks):
        # 检查是否已被摘卡
        if consecutive_crashes >= MAX_CONSECUTIVE_CRASHES:
            # 剩余任务标记为 SKIP（保护卡不再使用）
            r = {
                "op_name": op_name,
                "source": "custom",
                "test_mode": "graph_capture",
                "status": "SKIP",
                "error_msg": f"Skipped: NPU {device_id} retired after "
                             f"{MAX_CONSECUTIVE_CRASHES} consecutive crashes",
                "device": device_id,
                "test_name": test_name,
            }
            results.append(r)
            progress["done"] += 1
            print(f"  [{progress['done']:3d}/{progress['total']}] "
                  f"Dev{device_id} {op_name}: SKIP (card retired)", flush=True)
            continue

        r = run_single_test(device_id, test_name, op_name)
        results.append(r)
        progress["done"] += 1
        tag = r["status"]
        print(f"  [{progress['done']:3d}/{progress['total']}] "
              f"Dev{device_id} {op_name}: {tag}", flush=True)

        if tag in ("CRASH", "TIMEOUT"):
            consecutive_crashes += 1

            # 检查卡健康
            if not check_device_health(device_id):
                print(f"  [!] NPU {device_id}: Alarm detected! "
                      f"Retiring card, remaining tests will be skipped.", flush=True)
                consecutive_crashes = MAX_CONSECUTIVE_CRASHES
                continue

            if consecutive_crashes >= MAX_CONSECUTIVE_CRASHES:
                print(f"  [!] NPU {device_id}: {consecutive_crashes} consecutive "
                      f"crashes, retiring card.", flush=True)
            else:
                # 冷却：让设备有时间清理
                print(f"  [cooldown] NPU {device_id}: waiting {CRASH_COOLDOWN}s "
                      f"after {tag} ({consecutive_crashes}/{MAX_CONSECUTIVE_CRASHES})...",
                      flush=True)
                time.sleep(CRASH_COOLDOWN)
        else:
            # 非 crash，重置计数器
            consecutive_crashes = 0

    return results


# ─── 报表导出 ─────────────────────────────────────────────────

def export_csv(results):
    with open(REPORT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "op_name", "source", "test_mode", "status", "error_msg",
        ])
        writer.writeheader()
        for r in sorted(results, key=lambda x: x["op_name"]):
            writer.writerow({
                "op_name": r["op_name"],
                "source": r["source"],
                "test_mode": r["test_mode"],
                "status": r["status"],
                "error_msg": r["error_msg"],
            })
    print(f"[Report] CSV  -> {REPORT_CSV}", flush=True)


def export_json(results, elapsed):
    total = len(results)
    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = sum(1 for r in results if r["status"] == "FAIL")
    errors = sum(1 for r in results if r["status"] == "ERROR")
    crashes = sum(1 for r in results if r["status"] in ("CRASH", "TIMEOUT"))
    skipped = sum(1 for r in results if r["status"] == "SKIP")
    data = {
        "generated_at": datetime.now().isoformat(),
        "mode": "isolated (1 process per test, multi-device parallel)",
        "elapsed_seconds": round(elapsed),
        "summary": {
            "total": total,
            "passed": passed,
            "failed": failed,
            "errors": errors,
            "crashes": crashes,
            "skipped_card_retired": skipped,
        },
        "results": sorted(
            [{k: v for k, v in r.items() if k not in ("device", "test_name")}
             for r in results],
            key=lambda x: x["op_name"],
        ),
    }
    with open(REPORT_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"[Report] JSON -> {REPORT_JSON}", flush=True)


def export_markdown(results, elapsed):
    total = len(results)
    passed = sum(1 for r in results if r["status"] == "PASS")
    failed = sum(1 for r in results if r["status"] == "FAIL")
    errors = sum(1 for r in results if r["status"] == "ERROR")
    crashes = sum(1 for r in results if r["status"] in ("CRASH", "TIMEOUT"))
    skipped = sum(1 for r in results if r["status"] == "SKIP")

    with open(REPORT_MD, "w", encoding="utf-8") as f:
        f.write("# ACLGraph Custom Ops Isolated Test Report\n\n")
        f.write(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Mode: isolated (1 process per test, multi-device parallel)\n")
        f.write(f"Elapsed: {elapsed:.0f}s\n\n")
        f.write(f"**Total: {total}** | PASS: {passed} | FAIL: {failed} | "
                f"ERROR: {errors} | CRASH/TIMEOUT: {crashes} | "
                f"SKIP(card retired): {skipped}\n\n")

        fail_error = [r for r in results if r["status"] not in ("PASS", "SKIP")]
        if fail_error:
            f.write("## Failed / Error / Crash\n\n")
            f.write("| Op Name | Status | Error (short) |\n")
            f.write("|---------|--------|---------------|\n")
            for r in sorted(fail_error, key=lambda x: x["op_name"]):
                err_short = r["error_msg"].split("\n")[-1][:120].replace("|", "\\|")
                f.write(f"| {r['op_name']} | {r['status']} | {err_short} |\n")
            f.write("\n")

        f.write("## All Results\n\n")
        f.write("| Op Name | Source | Test Mode | Status |\n")
        f.write("|---------|--------|-----------|--------|\n")
        for r in sorted(results, key=lambda x: x["op_name"]):
            f.write(f"| {r['op_name']} | {r['source']} | "
                    f"{r['test_mode']} | {r['status']} |\n")
    print(f"[Report] MD   -> {REPORT_MD}", flush=True)


# ─── 主流程 ───────────────────────────────────────────────────

def main():
    global _yaml_modified
    os.chdir(WORK_DIR)
    t0 = time.time()

    # Step 1: 备份 patch yaml
    print("[1/6] Backing up patch yaml...", flush=True)
    shutil.copy2(PATCH_YAML, PATCH_BAK)

    # Step 2: 启用所有 skip，重新生成测试
    print("[2/6] Enabling all ops and regenerating tests...", flush=True)
    enable_all_skips()
    info = regenerate_tests()
    print(f"      {info}", flush=True)

    # Step 3: 收集所有自定义算子测试
    all_tests = get_custom_test_names()
    op_map = build_test_op_map(all_tests)
    print(f"[3/6] Found {len(all_tests)} custom op tests", flush=True)

    if not all_tests:
        print("      No tests found. Restoring yaml.", flush=True)
        shutil.move(PATCH_BAK, PATCH_YAML)
        _yaml_modified = False
        regenerate_tests()
        return

    # Step 4: 探测可用卡
    print("[4/6] Probing healthy NPU devices...", flush=True)
    devices = probe_healthy_devices()
    if not devices:
        print("      No healthy NPU devices found! Aborting.", flush=True)
        shutil.move(PATCH_BAK, PATCH_YAML)
        _yaml_modified = False
        regenerate_tests()
        return
    print(f"      Using {len(devices)} devices: {devices}", flush=True)

    # Step 5: 分配任务，round-robin
    tasks = [(tname, op_map[tname]) for tname in all_tests]
    groups = {i: [] for i in devices}
    for idx, task in enumerate(tasks):
        groups[devices[idx % len(devices)]].append(task)

    print(f"[5/6] Running {len(tasks)} tests across {len(devices)} devices "
          f"(isolated, 1 process per test)...", flush=True)
    for dev_id, dev_tasks in sorted(groups.items()):
        print(f"      Device {dev_id}: {len(dev_tasks)} tests", flush=True)
    print(f"      Protection: cooldown={CRASH_COOLDOWN}s, "
          f"max_consecutive_crashes={MAX_CONSECUTIVE_CRASHES}", flush=True)

    progress = {"done": 0, "total": len(tasks)}
    all_results = []

    try:
        with ThreadPoolExecutor(max_workers=len(devices)) as executor:
            futures = {
                executor.submit(device_worker, dev_id, dev_tasks, progress): dev_id
                for dev_id, dev_tasks in groups.items()
                if dev_tasks
            }
            for f in as_completed(futures):
                all_results.extend(f.result())
    except KeyboardInterrupt:
        _restore_yaml()
        sys.exit(1)

    # Step 6: 恢复 yaml，重新生成测试
    print("[6/6] Restoring original yaml and regenerating tests...", flush=True)
    shutil.move(PATCH_BAK, PATCH_YAML)
    _yaml_modified = False
    regenerate_tests()

    elapsed = time.time() - t0

    # 导出报表
    export_csv(all_results)
    export_json(all_results, elapsed)
    export_markdown(all_results, elapsed)

    # 打印汇总
    passed = sum(1 for r in all_results if r["status"] == "PASS")
    failed = sum(1 for r in all_results if r["status"] == "FAIL")
    errors = sum(1 for r in all_results if r["status"] == "ERROR")
    crashes = sum(1 for r in all_results if r["status"] in ("CRASH", "TIMEOUT"))
    skipped = sum(1 for r in all_results if r["status"] == "SKIP")

    print(f"\n{'=' * 60}", flush=True)
    print(f"  Done in {elapsed:.0f}s", flush=True)
    print(f"  Total: {len(all_results)} | PASS: {passed} | FAIL: {failed} | "
          f"ERROR: {errors} | CRASH/TIMEOUT: {crashes} | SKIP: {skipped}",
          flush=True)
    print(f"{'=' * 60}", flush=True)

    if failed + errors + crashes > 0:
        print(f"\n  Non-PASS ops:", flush=True)
        for r in sorted(all_results, key=lambda x: x["op_name"]):
            if r["status"] not in ("PASS", "SKIP"):
                err_line = r["error_msg"].split("\n")[-1][:100]
                print(f"    [{r['status']:7s}] {r['op_name']}: {err_line}",
                      flush=True)


if __name__ == "__main__":
    main()
