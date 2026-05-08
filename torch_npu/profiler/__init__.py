import torch_npu._C as _C
from torch_npu._C._profiler import ProfilerActivity
from torch_npu.utils._error_code import ErrCode, prof_error

from ._non_intrusive_profile import _NonIntrusiveProfile
from .experimental_config import (
    _ExperimentalConfig,
    AiCMetrics,
    ExportType,
    HostSystem,
    ProfilerLevel,
    supported_ai_core_metrics,
    supported_export_type,
    supported_profiler_level,
)
from .profiler import _KinetoProfile, profile, tensorboard_trace_handler
from .profiler_interface import supported_activities
from .scheduler import ProfilerAction, Schedule as schedule


__all__ = [
    "profile",
    "ProfilerActivity",
    "supported_activities",
    "tensorboard_trace_handler",
    "schedule",
    "ProfilerAction",
    "_ExperimentalConfig",
    "supported_profiler_level",
    "supported_ai_core_metrics",
    "supported_export_type",
    "ProfilerLevel",
    "AiCMetrics",
    "ExportType",
    "HostSystem",
]
