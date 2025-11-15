import pkgutil
import importlib
from ..utils.check_mode import is_inference_check

from .register_custom_pass import PRE_CUSTOME_PASS_REGISTER

for _, module_name, _ in pkgutil.iter_modules(__path__):
    importlib.import_module(f"{__name__}.{module_name}")


# pre 阶段当前 poc 版本只做图结构性优化,不涉及,算子融合。算子融合,内存操作需要放到post。
def run_register_pre_custom_passes(gm):
    if is_inference_check():
        for fn in PRE_CUSTOME_PASS_REGISTER:
            fn(gm)