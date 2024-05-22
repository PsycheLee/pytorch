import os
import logging
import uuid
import socket
import time
import torch
from torch.nn import Module

import torch_npu
from torch_npu.utils.error_code import ErrCode, pta_error


original_call = Module.__call__


class PerfDumpState:
    def __init__(self):
        self.module_dict = {}
        self.is_outer_call = True
        self.log_file_name = ""
        self.last_time = None
        self.has_log = False
    
    def is_child_module(self, module):
        for item in self.module_dict.items():
            if module in item[1]:
                return True
        return False

perf_dump_state = PerfDumpState()


def is_loss_module(module):
    return isinstance(module, torch.nn.modules.loss._Loss)


def _get_ip_address():
    hostname = socket.gethostname()
    ip_address = socket.gethostbyname(hostname)
    
    return ip_address


def _validate_path(path):
    if os.path.isabs(path) and os.path.exists(path):
        return True
    else:
        return False
    

def _get_perf_dump_path():
    perf_dump_path = os.environ.get("PTASavePath")
    if perf_dump_path and _validate_path(perf_dump_path):
        return perf_dump_path
    else:
        raise RuntimeError("PTASavePath is empty or invalid." + pta_error(ErrCode.VALUE))
    

def _setup_logger(name, path):
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    file_handler = logging.FileHandler(path)
    file_handler.setLevel(logging.INFO)

    formatter = logging.Formatter("%(message)s")
    file_handler.setFormatter(formatter)

    logger.addHandler(file_handler)
    logger.propagate = False


def _custom_call(self, *args, **kwargs):
    global perf_dump_state

    if not torch.npu.is_initialized():
        return original_call(self, *args, **kwargs)
    
    if not perf_dump_state.has_log:
        perf_dump_path = _get_perf_dump_path()
        pid = os.getpid()
        node_ip = _get_ip_address()
        device_id = torch_npu.npu.current_device()
        random_uuid = uuid.uuid4()
        perf_dump_state.log_file_name = os.path.join(perf_dump_path, f"perf_{node_ip}_{pid}_{device_id}.log")
        _setup_logger("perf_logger", perf_dump_state.log_file_name)
        logger = logging.getLogger("perf_logger")
        logger.info(f"[UUID]:{random_uuid}")
        logger.info("[FRAMEWORK]:PyTorch")
        perf_dump_state.has_log = True

    if perf_dump_state.is_outer_call:
        if not perf_dump_state.is_child_module(self) and not is_loss_module(self):
            current_time = int(time.time() * 1000)
            logger = logging.getLogger("perf_logger")
            logger.info(f"[STEPTIME]:{perf_dump_state.last_time},{current_time}")
            perf_dump_state.last_time = current_time
            module_list = []
            for _, module in self.named_modules():
                if self != module:
                    module_list.append(module)
            perf_dump_state.module_dict[self] = module_list
        perf_dump_state.is_outer_call = False
        self.visited = True

    tmp = original_call(self, *args, **kwargs)

    if hasattr(self, "visited") and self.visited:
        perf_dump_state.is_outer_call = True
        self.visited = False
    return tmp


def add_perf_dump_patch():
    perf_config = os.getenv("PerfConfig")
    config_dict = {}

    if perf_config:
        config_items = perf_config.split(',')
        for item in config_items:
            key_value = item.split(':')
            if len(key_value) == 2:
                key, value = key_value
                config_dict[key] = value

    enable_value = config_dict.get("enable", "false")
    perf_dump_enable = enable_value.lower() == "true"

    if perf_dump_enable:
        Module.__call__ = _custom_call
