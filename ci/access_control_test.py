# -*- coding: UTF-8 -*-

import os
import sys
import subprocess
import threading
import queue
import argparse
import time
from pathlib import Path
import random
import psutil
from access_control import (
    TestMgr,
    BASE_DIR, TEST_DIR, SLOW_TEST_BLOCKLIST, NOT_RUN_DIRECTLY, EXEC_TIMEOUT, NETWORK_OPS_DIR,
    TimingManager, get_file_path, parse_unit
)

# 通过环境变量控制是否启用 Bin-Packing 负载均衡（渐进灰度）
# 设置 PTA_TIMING_BALANCED=1 启用方案A（文件级 Bin-Packing）
# 设置 PTA_TIMING_BALANCED=2 启用方案B（含慢文件类级拆分）
try:
    _TIMING_BALANCED_MODE = int(os.getenv("PTA_TIMING_BALANCED", "0"))
except ValueError:
    _TIMING_BALANCED_MODE = 0


def exec_ut(files, timing_manager=None):
    """
    执行单元测试文件，其中存在失败，则标识异常并打印相关信息

    Args:
        files:          测试文件字典，格式见 TestMgr.get_test_files()
        timing_manager: 耗时管理器；非 None 时记录每个文件的实测耗时，
                        供下次 CI 运行的 Bin-Packing 使用
    """

    def get_op_name(ut_file):
        op_name = str(ut_file.split('/')[-1].split('.')[0])
        return op_name[5:] if op_name.startswith("test_") else op_name

    def get_ut_name(ut_file):
        # 取文件路径部分（去除类级后缀，如 "file.py::TestClass"）
        file_only = get_file_path(ut_file)
        if 'op-plugin' in str(Path(file_only)):
            return str(Path(file_only).relative_to(NETWORK_OPS_DIR))[:-3]
        return str(Path(file_only).relative_to(TEST_DIR))[:-3]

    def get_ut_cmd(ut_type, ut_file):
        """
        构建测试命令（不含 --init_method 和类过滤后缀）。
        --init_method 和类过滤（--  -k ClassName）由 run_tests 在命令末尾按序追加，
        以保证 --init_method 始终在 -- 分隔符之前。
        """
        cmd = [sys.executable, "run_test.py", "-v"]
        if ut_type == "op_ut_files":
            # do not skip ops related test entries
            return cmd + ["-e"] + SLOW_TEST_BLOCKLIST[1:] + ["-i", "test_ops", "--", "-k", "_" + get_op_name(ut_file)]

        file_only, _ = parse_unit(ut_file)
        if 'op-plugin' in str(Path(file_only)):
            cmd = [sys.executable, NETWORK_OPS_DIR / "run_test.py", "-v"]

        return cmd + ["-i", get_ut_name(ut_file)]

    def wait_thread(process, event_timer):
        process.wait()
        event_timer.set()

    def enqueue_output(out, log_queue):
        for line in iter(out.readline, b''):
            log_queue.put(line.decode('utf-8', errors='ignore'))
        out.close()
        return

    def start_thread(fn, *args):
        stdout_t = threading.Thread(target=fn, args=args)
        stdout_t.daemon = True
        stdout_t.start()

    def print_subprocess_log(log_queue):
        while not log_queue.empty():
            print((log_queue.get()).strip())

    def run_cmd_with_timeout(cmd, timing_info):
        """
        执行命令并等待，超时时强制终止子进程。

        Args:
            cmd:         子进程命令列表
            timing_info: 可变字典，用于向调用方返回 elapsed 和 timed_out 信息

        Returns:
            返回码（非 0 表示失败或超时）
        """
        os.chdir(str(TEST_DIR))
        stdout_queue = queue.Queue()
        event_timer = threading.Event()

        start_ts = time.monotonic()
        p = subprocess.Popen(cmd, stderr=subprocess.STDOUT, stdout=subprocess.PIPE)
        start_thread(wait_thread, p, event_timer)
        start_thread(enqueue_output, p.stdout, stdout_queue)

        ret = 0
        is_timed_out = False
        try:
            event_timer.wait(EXEC_TIMEOUT)
            ret = p.poll()
            if ret:
                print_subprocess_log(stdout_queue)
            if not event_timer.is_set():
                # 超时：强制终止子进程，ret 设为 1
                is_timed_out = True
                ret = 1
                parent_process = psutil.Process(p.pid)
                for children_process in parent_process.children(recursive=True):
                    children_process.kill()
                p.kill()
                p.terminate()
                print("Timeout: Command '{}' timed out after {} seconds".format(" ".join(cmd), EXEC_TIMEOUT))
                print_subprocess_log(stdout_queue)
        except Exception as err:
            ret = 1
            print(err)

        elapsed = time.monotonic() - start_ts
        # 超时时 elapsed 约等于 EXEC_TIMEOUT，作为合理的上界写入数据库
        timing_info['elapsed'] = elapsed
        timing_info['timed_out'] = is_timed_out
        return ret

    def run_tests(test_files):
        test_infos = []
        has_failed = 0
        init_method = random.randint(1, 2)
        for ut_type, ut_files in test_files.items():
            for ut_file in ut_files:
                file_only, class_name = parse_unit(ut_file)
                cmd = get_ut_cmd(ut_type, ut_file)

                if ut_type == "op_ut_files":
                    ut_info = "test_ops " + str(cmd[-1])
                else:
                    # ut_info 在追加 --init_method 和类过滤之前设置，保持与原始逻辑一致
                    if class_name:
                        ut_info = "{} [class:{}]".format(get_ut_name(ut_file), class_name)
                    else:
                        ut_info = str(cmd[-1])
                    # --init_method 必须在 -- 分隔符之前，故先于类过滤追加
                    if 'op-plugin' not in str(Path(file_only)):
                        cmd = cmd + ["--init_method={}".format(init_method)]
                    if class_name:
                        # 类级调度单元（方案B）：追加 -- -k ClassName，只跑该测试类
                        cmd = cmd + ["--", "-k", class_name]

                timing_info = {}
                ret = run_cmd_with_timeout(cmd, timing_info)

                # 记录实测耗时（若 timing_manager 已注入）；以文件路径为 key
                if timing_manager is not None:
                    timing_manager.record(
                        file_only,
                        timing_info.get('elapsed', EXEC_TIMEOUT),
                        timing_info.get('timed_out', False)
                    )

                if ret:
                    has_failed = ret
                    test_infos.append("exec ut {} failed.".format(ut_info))
                else:
                    test_infos.append("exec ut {} success.".format(ut_info))
                init_method = 2 if init_method == 1 else 1
        return has_failed, test_infos

    ret_status, exec_infos = run_tests(files)

    # 将本次实测耗时持久化（失败时仅打印警告，不影响 CI 返回码）
    if timing_manager is not None:
        try:
            timing_manager.flush_session()
        except Exception as err:
            print("Warning: 耗时数据写入失败（不影响测试结果）: {}".format(err))

    print("***** Total result:")
    for exec_info in exec_infos:
        print(exec_info)
    return ret_status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Control needed ut cases')
    parser.add_argument('--all', action="store_true", help='Run all testcases')
    parser.add_argument('--distributed', action="store_true", help='Run distributed testcases')
    parser.add_argument('--inductor', action="store_true", help='Run inductor testcases')
    parser.add_argument('--rank', default=0, type=int, help='Index of current ut nodes')
    parser.add_argument('--world_size', default=0, type=int, help='Number of ut nodes')
    parser.add_argument('--network_ops', action="store_true", help='Run network_ops testcases in the op-plugin repo')
    parser.add_argument(
        '--merge-timing', action="store_true",
        help='Merge session timing files into master database on OBS. '
             'Run this after all parallel containers complete (timing-merge node). '
             'Requires PTA_TIMING_OBS_MASTER and PTA_TIMING_OBS_SESSION_DIR to be set.'
    )
    options = parser.parse_args()
    print(f"options: {options}")

    # --merge-timing 模式：合并各容器会话耗时数据，更新 OBS 主数据库
    # 在流水线中作为独立的后置节点运行，等待所有并行容器完成后执行一次
    if options.merge_timing:
        import tempfile
        import importlib.util
        _update_timing_path = str(BASE_DIR / 'ci' / 'update_timing.py')
        spec = importlib.util.spec_from_file_location("update_timing", _update_timing_path)
        _update_timing = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(_update_timing)
        with tempfile.TemporaryDirectory(prefix='ci_timing_') as _tmpdir:
            _ret = _update_timing.run_obs_workflow(Path(_tmpdir))
        print("timing merge exit code: {}".format(_ret))
        sys.exit(_ret)

    cur_modify_files = str(BASE_DIR / 'modify_files.txt')
    test_mgr = TestMgr()

    if options.all:
        test_mgr.load_all_ut(options.distributed, options.network_ops)
    elif options.distributed:
        test_mgr.load_distributed_ut()
    elif options.network_ops:
        test_mgr.load_op_plugin_ut()
    elif options.inductor:
        test_mgr.load_inductor_ut()
    elif os.path.exists(cur_modify_files):
        test_mgr.load(cur_modify_files, world_size=options.world_size)
        test_mgr.analyze()
    else:
        test_mgr.load_core_ut()
    test_mgr.exclude_test_files(not_run_files=NOT_RUN_DIRECTLY, mode="not_run_directly")

    # 初始化耗时数据库管理器（仅在启用 Bin-Packing 时使用）
    timing_mgr = None
    if _TIMING_BALANCED_MODE > 0:
        # 传入 rank 用于生成唯一会话文件名，避免多容器写竞争
        timing_mgr = TimingManager(BASE_DIR / 'ci', rank=options.rank)
        timing_mgr.load()
        print(f"Bin-Packing 负载均衡已启用（模式={_TIMING_BALANCED_MODE}，rank={options.rank}）")

    if options.rank > 0 and options.world_size > 0:
        # 方案B（类级拆分）仅在模式 2 下启用
        enable_class_split = (_TIMING_BALANCED_MODE >= 2)
        test_mgr.split_test_files(
            options.rank, options.world_size,
            timing_manager=timing_mgr,
            enable_class_split=enable_class_split
        )
    cur_test_files = test_mgr.get_test_files()

    test_mgr.print_modify_files()
    test_mgr.print_ut_files()
    test_mgr.print_op_ut_files()

    ret_ut = exec_ut(cur_test_files, timing_manager=timing_mgr)
    sys.exit(ret_ut)
