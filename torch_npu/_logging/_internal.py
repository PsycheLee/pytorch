import os
import logging
import torch._logging._internal
from torch_npu import _C

original_register_log = torch._logging._internal.register_log


def _register_log(alias, log_name): 
    original_register_log(alias, log_name)
    if isinstance(log_name, str):
        log_name = [log_name]
    _C._logging._LogContext.GetInstance().addLoggerName(alias, log_name)


def _set_logs(**kwargs):
    if os.environ.get('TORCH_LOGS', None) is not None:
        return
    loggerLevels = {}
    allLevel = logging.WARN
    for key, value in kwargs.items():
        if key == "distributed":
            loggerLevels["distributed"] = value
        elif key == "modules":
            loggerLevels.update(value)
        elif key == "all":
            allLevel = value
    _C._logging._LogContext.GetInstance().setLogs(allLevel, loggerLevels)


def _trigger_set_logs_decirator(func):
    def wrapper(*args, **kwargs):
        result = func(*args, **kwargs)
        _set_logs(**kwargs)
        return result
    return wrapper


def _logging_patch():
    torch._logging.set_logs = _trigger_set_logs_decirator(torch._logging.set_logs)
    torch._logging._internal.register_log = _register_log


def _add_logging_module():
    _register_log("memory", "torch_npu.memory")
    _register_log("delivery", "torch_npu.delivery")
