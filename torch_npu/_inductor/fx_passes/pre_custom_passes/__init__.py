import pkgutil
import importlib

from .register_custom_pass import PRE_CUSTOME_PASS_REGISTER

for _, module_name, _ in pkgutil.iter_modules(__path__):
    importlib.import_module(f"{__name__}.{module_name}")


def run_register_pre_custom_passes(gm):
    for fn in PRE_CUSTOME_PASS_REGISTER:
        fn(gm)