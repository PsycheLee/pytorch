import pkgutil
import importlib
from ..utils.check_mode import is_inference_check
from .register_custom_pass import POST_CUSTOME_PASS_REGISTER
from ..utils.fx_pass_level import FxPassLevel
from ..utils.logger_config import setup_logger


logger = setup_logger(__name__)
for _, module_name, _ in pkgutil.iter_modules(__path__):
    importlib.import_module(f"{__name__}.{module_name}")


def run_register_post_custom_passes(gm):
    logger.debug(f"before post_grad graph optimizer pass, graph is: {gm}")
    if is_inference_check():
        for level in sorted(FxPassLevel):
            for fn in POST_CUSTOME_PASS_REGISTER[level]:
                fn(gm)

        logger.debug(f"after post_grad graph optimizer pass, graph is: {gm}")
        