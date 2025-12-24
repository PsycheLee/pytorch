from typing import Callable, Any
from ..utils.fx_pass_level import FxPassLevel
from ..utils.logger_config import setup_logger


logger = setup_logger(__name__)
POST_CUSTOME_PASS_REGISTER = {level: [] for level in FxPassLevel}


def register_post_pass(fx_pass_level: int = FxPassLevel.LEVEL1):
    def decorator(fn: Callable) -> Callable:

        logger.debug(
            "Registering function %s from module %s with fx_pass_level=%s",
            fn.__name__, fn.__module__, fx_pass_level
        )
        POST_CUSTOME_PASS_REGISTER[fx_pass_level].append(fn)
        return fn
    return decorator