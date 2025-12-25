import logging
import os


LOG_LEVEL = os.environ.get("GRAPH_OPTIMIZER_LOG_LEVEL")


def setup_logger(name: str = None):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(name)s [%(levelname)s] %(message)s",
        force=True
    )

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    if LOG_LEVEL == "debug":
        logger.setLevel(logging.DEBUG)
    return logger