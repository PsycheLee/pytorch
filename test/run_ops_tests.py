"""
This file provides a tool to pull all ops related tests running on multiple NPUs.
Parameters need to specify:
all_test_names_path: path of test names file.
MAX_TIME_PER_CASE: max running time for each process, default is 5 min
MAX_PROC: max num of processes, default is 10.
result_file: file name to store fail tests.
"""

import subprocess
import time
from collections import defaultdict
import os
import argparse
import torch
import torch_npu

parser = argparse.ArgumentParser(description="options of run all ops tests")
parser.add_argument("--file", help="file of all test names")
args = parser.parse_args()

MAX_TIME_PER_CASE = 3000
MAX_PROC = 10
proc_pool = []
block_list = []
all_test_names_path = args.file
result_file = "result.log"
num_npus = torch.npu.device_count()


def get_all_test_names(file_name):
    with open(file_name, "r") as f:
        tests = f.read().splitlines()
    return tests

tests_ = [n for n in get_all_test_names(all_test_names_path) if n.startswith("test_")]

def write_result(name):
    with open(result_file, "a") as f:
        f.write(name + '\n')

def check_proc(proc):
    name, proc, prev_time = proc
    flag = proc.poll()
    if flag is None:
        if time.time() - prev_time > MAX_TIME_PER_CASE:
            proc.kill()
            proc.terminate()
            write_result(name)
            return True
        return False
    elif flag == 0:
        return True
    else:
        write_result(name)
        return True


def congestion_control():
    while len(proc_pool) > MAX_PROC:
        q_length = len(proc_pool)
        for _ in range(q_length):
            check_end = check_proc(proc_pool[0])
            if check_end:
                proc_pool.pop(0)
            else:
                proc_pool.append(proc_pool.pop(0))
        time.sleep(2)

def run_tests():
    curr_id = 0
    for test in tests_:
        congestion_control()
        if test.startswith("test_"):
            try:
                with open(os.path.join("logs", "{}.log".format(test)), "w") as f:
                    p = subprocess.Popen(['python3', '../test/test_ops.py', '-v', '-k', test, str(curr_id)],
                                         stdout=f, stderr=subprocess.STDOUT, preexec_fn=os.setsid)
                    proc_pool.append((test, p, time.time()))
            except subprocess.CalledProcessError:
                block_list.append(test)
                with open(result_file, "a") as f:
                    f.write(test + '\n')
                proc_pool.pop(0)

        curr_id = (curr_id + 1) % num_npus

if __name__ == "__main__":
    run_tests()
