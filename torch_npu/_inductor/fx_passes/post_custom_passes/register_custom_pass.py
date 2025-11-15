import logging


POST_CUSTOME_PASS_REGISTER = []
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def register_post_pass(fn):
    logger.info("Registering function %s from module %s", fn.__name__, fn.__module__)
    POST_CUSTOME_PASS_REGISTER.append(fn)
    return fn