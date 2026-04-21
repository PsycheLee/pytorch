import torch_npu._C as _C
from torch_npu._C._profiler import ProfilerActivity

from .profiler import (
    profile,
    _KinetoProfile,
    tensorboard_trace_handler)
from .profiler_interface import supported_activities
from .scheduler import Schedule as schedule
from .scheduler import ProfilerAction
from .experimental_config import _ExperimentalConfig, supported_profiler_level, supported_ai_core_metrics, \
    supported_export_type, ProfilerLevel, AiCMetrics, ExportType, HostSystem
from ._non_intrusive_profile import _NonIntrusiveProfile
from torch_npu.utils._error_code import ErrCode, prof_error

__all__ = ["profile", "ProfilerActivity", "supported_activities", "tensorboard_trace_handler", "schedule",
           "ProfilerAction", "_ExperimentalConfig", "supported_profiler_level", "supported_ai_core_metrics",
           "supported_export_type", "ProfilerLevel", "AiCMetrics", "ExportType", "HostSystem"]


_PROFILER_INITIALIZED = False


def initialize_profiler(force: bool = False):
    """
    Explicit initialization entry for torch_npu profiler subsystem.
    """
    global _PROFILER_INITIALIZED

    if _PROFILER_INITIALIZED and not force:
        return
    
    # check if profiler is init
    if not hasattr(_C, "_profiler"):
        raise RuntimeError("torch_npu._C._profiler is not initialized")

    _NonIntrusiveProfile.init()
    _PROFILER_INITIALIZED = True
