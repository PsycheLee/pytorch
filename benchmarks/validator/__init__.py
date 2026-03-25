from validator.session import PrecisionSession
from validator.schema import ValidationReport, ComparisonResult, KernelInfo
from validator.auto import enable, disable, capture, start_capture, stop_capture, report

__all__ = [
    # Auto API (recommended)
    "enable",
    "disable",
    "capture",
    "start_capture",
    "stop_capture",
    "report",
    # Session API
    "PrecisionSession",
    # Data classes
    "ValidationReport",
    "ComparisonResult",
    "KernelInfo",
]

import os as _os

if _os.environ.get("VALIDATOR_ENABLE", "0") in ("1", "true", "True", "yes"):
    from validator.auto import _auto_enable_from_env
    _auto_enable_from_env()
