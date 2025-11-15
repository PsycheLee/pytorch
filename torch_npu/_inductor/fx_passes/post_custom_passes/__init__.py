import pkgutil
import importlib
from ..utils.check_mode import is_inference_check

from .register_custom_pass import POST_CUSTOME_PASS_REGISTER

for _, module_name, _ in pkgutil.iter_modules(__path__):
    importlib.import_module(f"{__name__}.{module_name}")


def run_register_post_custom_passes(gm):
    # 当前融合只对有推理侧进行区分
    # 算子融合、cast优化、内存排布优化均放在此处进行操作
    if is_inference_check():
        for fn in POST_CUSTOME_PASS_REGISTER:
            fn(gm)