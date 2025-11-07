import pkgutil
import importlib
import logging


POST_GRAPH_CUSTOME_POST_PASS_REGISTER = []
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def register_post_grad_custom_post_pass(fn):
    logger.info("Registering function %s from module %s", fn.__name__, fn.__module__)
    POST_GRAPH_CUSTOME_POST_PASS_REGISTER.append(fn)
    return fn

for _, module_name, _ in pkgutil.iter_modules(__path__):
    importlib.import_module(f"{__name__}.{module_name}")


def run_post_grad_custom_post_pass(gm):
    for fn in POST_GRAPH_CUSTOME_POST_PASS_REGISTER:
        fn(gm)