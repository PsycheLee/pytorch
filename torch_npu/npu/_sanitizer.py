"""
NPU Sanitizer Module for detecting synchronization errors and missing record_stream calls.

This module provides NPUSanitizer which can detect:
1. Data races (unsynchronized access to the same memory from different streams)
2. Missing record_stream calls when tensors are used across streams (optional)

Usage:
    # Enable via environment variable
    export TORCH_NPU_SANITIZER=1

    # Enable record_stream detection (disabled by default)
    export TORCH_NPU_SANITIZER_CHECK_RECORD_STREAM=1

    # Or enable programmatically
    import torch_npu.npu._sanitizer as sanitizer
    sanitizer.enable_npu_sanitizer()
"""

import os
import atexit

import torch_npu
import torch_npu.utils._npu_trace as npu_trace
import torch_npu.npu._stream_check as stream_check
import torch_npu.npu._kernel_check as kernel_check
from torch_npu.utils.utils import _print_warn_log
from torch_npu.npu._stream_check import apply_sanitizer_patch


class SanitizerMode:
    STREAM = 0
    KERNEL = 1


class NPUSanitizer:
    """NPU Sanitizer for detecting synchronization errors.

    This sanitizer can operate in two modes:
    1. STREAM mode: Detects data races and optionally missing record_stream calls
    2. KERNEL mode: Traces ACL operator execution with Python stack traces

    The mode is automatically selected based on environment variables:
    - If ASCEND_OPP_DEBUG_PATH is set: KERNEL mode
    - Otherwise: STREAM mode
    """

    def __init__(self):
        self.event_handler = None
        self.dispatch = None
        self.kernel_path_manager = None
        self.mode = SanitizerMode.STREAM
        self.opp_debug_path = os.path.join(os.getcwd(), "opp_debug_path")
        self.opp_debug_kernel_path = os.getenv('ASCEND_OPP_DEBUG_PATH')
        self.enabled = False
        # record_stream detection is disabled by default, enable with:
        # TORCH_NPU_SANITIZER_CHECK_RECORD_STREAM=1
        self.check_record_stream = os.getenv('TORCH_NPU_SANITIZER_CHECK_RECORD_STREAM', '0') == '1'

    def enable(self):
        """Enable the NPU sanitizer."""
        if self.opp_debug_kernel_path:
            success = self.enable_kernel_check()
            self.mode = SanitizerMode.KERNEL
        else:
            success = self.enable_stream_check()
            self.mode = SanitizerMode.STREAM
        if not self.enabled and success:
            torch_npu._C._activate_npu_trace(self.mode)
            self.enabled = True

    def enable_kernel_check(self) -> bool:
        """Enable kernel execution tracing mode."""
        if not self.opp_debug_kernel_path:
            _print_warn_log("ASCEND_OPP_DEBUG_PATH is not set! TORCH_NPU_SANITIZER takes no effect!")
            return False
        self.kernel_path_manager = kernel_check.KernelPathManager()
        if not os.path.exists(self.opp_debug_path):
            return False
        self.event_handler = kernel_check.EventHandler()
        npu_trace.register_callback_for_acl_start_execution(
            self.event_handler._handle_acl_start_execution,
            "handle_acl_start_execution"
        )
        npu_trace.register_callback_for_acl_finish_execution(
            self.event_handler._handle_acl_finish_execution,
            "handle_acl_finish_execution"
        )
        return True

    def enable_stream_check(self) -> bool:
        """Enable stream synchronization checking mode with optional record_stream detection."""
        # Use our extended NPUEventHandler which inherits from PyTorch's EventHandler
        self.event_handler = stream_check.NPUEventHandler(
            check_record_stream=self.check_record_stream
        )
        self.dispatch = stream_check.NPUSanitizerDispatchMode(
            self.event_handler,
            check_record_stream=self.check_record_stream
        )
        self.dispatch.__enter__()
        npu_trace.register_callback_for_npu_event_creation(
            self.event_handler._handle_event_creation,
            "handle_event_creation"
        )
        npu_trace.register_callback_for_npu_event_deletion(
            self.event_handler._handle_event_deletion,
            "handle_event_deletion"
        )
        npu_trace.register_callback_for_npu_event_record(
            self.event_handler._handle_event_record,
            "handle_event_record"
        )
        npu_trace.register_callback_for_npu_event_wait(
            self.event_handler._handle_event_wait,
            "handle_event_wait"
        )
        npu_trace.register_callback_for_npu_memory_allocation(
            self.event_handler._handle_memory_allocation,
            "handle_memory_allocation"
        )
        npu_trace.register_callback_for_npu_memory_deallocation(
            self.event_handler._handle_memory_deallocation,
            "handle_memory_deallocation"
        )
        npu_trace.register_callback_for_npu_stream_creation(
            self.event_handler._handle_stream_creation,
            "handle_stream_creation"
        )
        npu_trace.register_callback_for_npu_device_synchronization(
            self.event_handler._handle_device_synchronization,
            "handle_device_synchronization"
        )
        npu_trace.register_callback_for_npu_stream_synchronization(
            self.event_handler._handle_stream_synchronization,
            "handle_stream_synchronization"
        )
        npu_trace.register_callback_for_npu_event_synchronization(
            self.event_handler._handle_event_synchronization,
            "handle_event_synchronization"
        )
        # Register callback for record_stream (from C++ layer)
        if self.check_record_stream:
            npu_trace.register_callback_for_npu_record_stream(
                self.event_handler._handle_record_stream,
                "handle_record_stream"
            )
        return True

    def __del__(self):
        if self.dispatch:
            self.dispatch.__exit__(None, None, None)

    def clear_debug_env(self):
        if self.kernel_path_manager:
            self.kernel_path_manager.clear_debug_env()


def enable_npu_sanitizer():
    """Enable NPU Sanitizer.

    The sanitizer will begin to analyze low-level NPU calls invoked by torch functions
    for synchronization errors and optionally missing record_stream calls.
    All errors found will be printed to the standard error output along with stack traces.

    For best results, the sanitizer should be enabled at the very beginning of the program
    by setting the TORCH_NPU_SANITIZER environment variable.

    Environment variables:
        TORCH_NPU_SANITIZER: Set to '1' to enable the sanitizer
        TORCH_NPU_SANITIZER_CHECK_RECORD_STREAM: Set to '1' to enable record_stream checking (disabled by default)
        ASCEND_OPP_DEBUG_PATH: Set to enable kernel tracing mode
    """
    npu_sanitizer.enable()


npu_sanitizer = NPUSanitizer()

atexit.register(npu_sanitizer.clear_debug_env)
