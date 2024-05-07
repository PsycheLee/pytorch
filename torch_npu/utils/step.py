import os
import uuid
import socket
import time
from datetime import datetime
import torch
from torch.nn import Module

import torch_npu
from torch_npu.utils.error_code import ErrCode, pta_error


original_call = Module.__call__
Module.module_dict = {}
Module.is_outer_call = True
Module.visited = False
log_file_name = ""
last_time = None
has_log = False


def is_child_module(module):
    for item in Module.module_dict.items():
        if module in item[1]:
            return True
    return False


def get_ip_address():
    hostname = socket.gethostname()
    ip_address = socket.gethostbyname(hostname)
    
    return ip_address

# def calculate_elapsed_time(start_time, end_time):
#     if start_time is None:
#         return "N/A"
#     else:
#         start_time_dt = datetime.strptime(start_time, "%Y-%m-%d %H:%M:%S.%f")
#         end_time_dt = datetime.strptime(end_time, "%Y-%m-%d %H:%M:%S.%f")
#         elapsed_time = end_time_dt - start_time_dt
#         elapsed_seconds = elapsed_time.total_seconds()
#         elapsed_milliseconds = elapsed_seconds * 1000
#         return "{:.3f} ms".format(elapsed_milliseconds)
def validate_path(path):
    if os.path.isabs(path) and os.path.exists(path):
        return True
    else:
        return False
    

def get_perf_dump_path():
    perf_dump_path = os.environ.get("PERF_DUMP_PATH")
    if perf_dump_path and validate_path(perf_dump_path):
        return perf_dump_path
    else:
        # warnings.warn("PERF_DUMP_PATH is invalid, use the default PERF_DUMP_PATH, /root/ascend/log/debug/")
        raise RuntimeError("PERF_DUMP_PATH is empty or invalid." + pta_error(ErrCode.VALUE))

def custom_call(self, *args, **kwargs):
    global has_log
    global last_time
    global log_file_name
    if not torch.npu.is_initialized():
        return original_call(self, *args, **kwargs)
    if not has_log:
        # if not torch.npu.is_initialized():
        #     return original_call(self, *args, **kwargs)
        perf_dump_path = get_perf_dump_path()
        pid = os.getpid()
        node_ip = get_ip_address()
        device_id = torch_npu.npu.current_device()
        random_uuid = uuid.uuid4()
        # global_rankid = os.getenv("RANK", "-1")
        # log_file_name = os.path.join(perf_dump_path, f"perf_dump_{pid}_{node_ip}_{device_id}.log")
        log_file_name = os.path.join(perf_dump_path, f"perf_{node_ip}_{pid}_{device_id}.log")
        with open(log_file_name, 'a') as log_file:
            log_file.write(f"[UUID]:{random_uuid}\n")
            log_file.write("[FRAMEWORK]:PyTorch\n")
                # log_file.write(f"[GLOBAL RANKID]:{global_rankid}\n")
        # print("perf_dump_path:", log_file_name)
        has_log = True
    if Module.is_outer_call:
        if not is_child_module(self):
            # current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
            current_time = int(time.time() * 1000)
            # elapsed_time = calculate_elapsed_time(last_time, current_time)
            with open(log_file_name, 'a') as log_file:
                # log_file.write("[STEPTIME]: recode_time, st1:{}, st2:{}, elapsed_time:{}\n".format(last_time, current_time, elapsed_time))
                log_file.write("[STEPTIME]:{},{}\n".format(last_time, current_time))
            last_time = current_time
            module_list = []
            for _, module in self.named_modules():
                if self != module:
                    module_list.append(module)
            Module.module_dict[self] = module_list
        Module.is_outer_call = False
        self.visited = True
    tmp = original_call(self, *args, **kwargs)
    if hasattr(self, "visited") and self.visited:
        Module.is_outer_call = True
        self.visited = False
    return tmp


def add_step_patch():
    perf_dump_enable = os.getenv("PERF_DUMP_ENABLE", "0")
    if perf_dump_enable not in ["0", "1"]:
        raise ValueError("PERF_DUMP_ENABLE should be 0 or 1!" + pta_error(ErrCode.VALUE))
    if int(perf_dump_enable):
        # global log_file_name
        # perf_dump_path = get_perf_dump_path()
        # pid = os.getpid()
        # device_id = torch_npu.npu.current_device()
        # node_ip = get_ip_address()
        # random_uuid = uuid.uuid4()
        # # global_rankid = os.getenv("RANK", "-1")
        # log_file_name = os.path.join(perf_dump_path, f"perf_dump_{node_ip}_{pid}_{device_id}.log")
        # with open(log_file_name, 'a') as log_file:
        #     log_file.write("[FRAMEWORK]:PyTorch\n")
        #     log_file.write(f"[UUID]:{random_uuid}\n")
        #     # log_file.write(f"[GLOBAL RANKID]:{global_rankid}\n")
        # print("perf_dump_path:", log_file_name)
        Module.__call__ = custom_call
