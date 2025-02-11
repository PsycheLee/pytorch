__all__ = []

import os
import re
import logging
import torch._logging._internal
from torch_npu import _C
from ._internal import _logging_patch, _add_logging_module


_C._logging_init()
_logging_patch()
_add_logging_module()


def _update_log_state_from_env():
    log_setting = os.environ.get("TORCH_NPU_LOGS", None)
    if log_setting is not None:
        settings = re.sub(r"\s+", "", log_setting)
        log_names = settings.split(",")

        def get_name_level_pair(name):
            clean_name = name.replace("+", "")
            clean_name = clean_name.replace("-", "")

            if name[0] == "+":
                level = logging.DEBUG
            elif name[0] == "-":
                level = logging.ERROR
            else:
                level = logging.INFO
            
            return clean_name, level

        allLevel = logging.WARN
        moduleLevels = {}
        for log_name in log_names:
            name, level = get_name_level_pair(log_name)
            if name == "all":
                allLevel = level
            else:
                moduleLevels[name] = level
        _C._logging._LogContext.GetInstance().setLogs(allLevel, moduleLevels)

        log_names = list(filter(lambda log_name:
            torch._logging._internal._is_valid_module(get_name_level_pair(log_name)[0]), log_names))
        log_setting = ",".join(log_names)
        if log_setting != "":
            os.environ["TORCH_LOGS"] = log_setting
            torch._logging._internal._update_log_state_from_env()

_update_log_state_from_env()
