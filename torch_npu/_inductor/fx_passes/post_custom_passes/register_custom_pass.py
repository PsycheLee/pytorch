from typing import Callable, Any
from ..utils.fx_pass_level import FxPassLevel
from ...config import log


POST_CUSTOME_PASS_REGISTER = {level: [] for level in FxPassLevel}


def register_post_pass(fx_pass_level: int = FxPassLevel.LEVEL1):
    def decorator(fn: Callable) -> Callable:

        log.debug(f"Registering function {fn.__name__} from module {fn.__module__} with fx_pass_level={fx_pass_level}")
        POST_CUSTOME_PASS_REGISTER[fx_pass_level].append(fn)
        return fn
    return decorator