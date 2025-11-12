import logging


PRE_CUSTOME_PASS_REGISTER = []
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def register_pre_pass(fn):
    logger.info("Registering function %s from module %s", fn.__name__, fn.__module__)
    PRE_CUSTOME_PASS_REGISTER.append(fn)
    return fn