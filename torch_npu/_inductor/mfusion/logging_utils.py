import logging
import os


_MFUSION_LOG_LEVEL_ENV = "MFUSION_PTA_LOG_LEVEL"
_MFUSION_LOG_LEVELS = {
    "DEBUG": logging.DEBUG,
    "INFO": logging.INFO,
    "WARNING": logging.WARNING,
    "WARN": logging.WARNING,
    "ERROR": logging.ERROR,
    "CRITICAL": logging.CRITICAL,
}


def get_mfusion_log_level(default: int = logging.WARNING) -> int:
    level = os.getenv(_MFUSION_LOG_LEVEL_ENV, str(default)).strip()
    if not level:
        return default
    if level.isdigit():
        return int(level)
    return _MFUSION_LOG_LEVELS.get(level.upper(), default)
