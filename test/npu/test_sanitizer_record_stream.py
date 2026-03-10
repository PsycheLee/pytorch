"""
Test cases for NPU Sanitizer with record_stream detection.

These tests verify that the sanitizer can detect:
1. Data races (unsynchronized access)
2. Missing record_stream calls

Note: record_stream detection is disabled by default.
Set TORCH_NPU_SANITIZER_CHECK_RECORD_STREAM=1 to enable it.
"""

import sys
import unittest
from unittest import mock

import torch
import torch.cuda._sanitizer as csan
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.npu._stream_check import (
    NPUEventHandler,
    NPUArgumentHandler,
    NPUTensorInfo,
    MissingRecordStreamError,
)


class TestNPUTensorInfo(TestCase):
    """Test the NPUTensorInfo dataclass."""

    def test_default_values(self):
        """Test default values of NPUTensorInfo."""
        info = NPUTensorInfo(None)
        self.assertIsNone(info.allocation_stream)
        self.assertEqual(info.recorded_streams, set())
        self.assertEqual(info.used_streams, set())


class TestNPUEventHandler(TestCase):
    """Test the NPUEventHandler class."""

    def test_inherits_from_cuda_event_handler(self):
        """Test that NPUEventHandler inherits from PyTorch's EventHandler."""
        handler = NPUEventHandler(check_record_stream=False)
        self.assertIsInstance(handler, csan.EventHandler)

    def test_handle_memory_allocation(self):
        """Test memory allocation handling."""
        handler = NPUEventHandler(check_record_stream=True)
        handler._handle_memory_allocation(0x1000)

        info = handler.tensors_accessed.get_tensor_info(0x1000)
        self.assertIsNotNone(info)

    def test_handle_stream_creation(self):
        """Test stream creation handling."""
        handler = NPUEventHandler(check_record_stream=True)
        handler._handle_stream_creation(1)

        self.assertIn(1, handler.syncs.current_sync_states)

    def test_handle_record_stream(self):
        """Test record_stream call handling."""
        handler = NPUEventHandler(check_record_stream=True)
        handler._handle_memory_allocation(0x1000)

        handler._handle_record_stream(0x1000, 1)

        info = handler._npu_tensors_accessed[0x1000]
        self.assertIn(1, info.recorded_streams)

    def test_detect_missing_record_stream(self):
        """Test detection of missing record_stream."""
        handler = NPUEventHandler(check_record_stream=True)

        # Simulate memory allocation
        handler._handle_memory_allocation(0x1000)

        # First use on stream 1
        handler._handle_kernel_launch(
            stream=1,
            read_only=set(),
            read_write={0x1000},
            outputs={0x1000},
            operator="aten::empty",
            tensor_aliases={0x1000: ["self"]},
        )

        # Use on stream 2 without synchronization or record_stream
        # This should trigger MissingRecordStreamError
        errors = handler._handle_kernel_launch(
            stream=2,
            read_only={0x1000},
            read_write=set(),
            outputs=set(),
            operator="aten::add",
            tensor_aliases={0x1000: ["other"]},
        )

        # Should detect missing record_stream
        self.assertTrue(len(errors) > 0)
        self.assertTrue(any(isinstance(e, MissingRecordStreamError) for e in errors))

    def test_no_error_with_record_stream(self):
        """Test that no error is raised when record_stream is called."""
        handler = NPUEventHandler(check_record_stream=True)

        # Simulate memory allocation
        handler._handle_memory_allocation(0x1000)

        # First use on stream 1
        handler._handle_kernel_launch(
            stream=1,
            read_only=set(),
            read_write={0x1000},
            outputs={0x1000},
            operator="aten::empty",
            tensor_aliases={0x1000: ["self"]},
        )

        # Call record_stream for stream 2
        handler._handle_record_stream(0x1000, 2)

        # Use on stream 2 - should not trigger error
        errors = handler._handle_kernel_launch(
            stream=2,
            read_only={0x1000},
            read_write=set(),
            outputs=set(),
            operator="aten::add",
            tensor_aliases={0x1000: ["other"]},
        )

        # Should not detect missing record_stream
        self.assertFalse(any(isinstance(e, MissingRecordStreamError) for e in errors))

    def test_no_error_with_synchronization(self):
        """Test that no error is raised when streams are synchronized."""
        handler = NPUEventHandler(check_record_stream=True)

        # Simulate memory allocation
        handler._handle_memory_allocation(0x1000)

        # Create streams
        handler._handle_stream_creation(1)
        handler._handle_stream_creation(2)

        # First use on stream 1
        handler._handle_kernel_launch(
            stream=1,
            read_only=set(),
            read_write={0x1000},
            outputs={0x1000},
            operator="aten::empty",
            tensor_aliases={0x1000: ["self"]},
        )

        # Synchronize all streams
        handler._handle_device_synchronization()

        # Use on stream 2 - should not trigger error due to sync
        errors = handler._handle_kernel_launch(
            stream=2,
            read_only={0x1000},
            read_write=set(),
            outputs=set(),
            operator="aten::add",
            tensor_aliases={0x1000: ["other"]},
        )

        # Should not detect missing record_stream due to synchronization
        self.assertFalse(any(isinstance(e, MissingRecordStreamError) for e in errors))

    def test_record_stream_disabled(self):
        """Test that record_stream detection can be disabled."""
        handler = NPUEventHandler(check_record_stream=False)

        # Simulate memory allocation
        handler._handle_memory_allocation(0x1000)

        # First use on stream 1
        handler._handle_kernel_launch(
            stream=1,
            read_only=set(),
            read_write={0x1000},
            outputs={0x1000},
            operator="aten::empty",
            tensor_aliases={0x1000: ["self"]},
        )

        # Use on stream 2 - should NOT trigger error when disabled
        errors = handler._handle_kernel_launch(
            stream=2,
            read_only={0x1000},
            read_write=set(),
            outputs=set(),
            operator="aten::add",
            tensor_aliases={0x1000: ["other"]},
        )

        # Should NOT detect missing record_stream when disabled
        self.assertFalse(any(isinstance(e, MissingRecordStreamError) for e in errors))


class TestNPUArgumentHandler(TestCase):
    """Test the NPUArgumentHandler class."""

    def test_parse_inputs(self):
        """Test parsing input arguments."""
        handler = NPUArgumentHandler()

        # Create mock schema
        mock_schema = mock.MagicMock()
        mock_arg = mock.MagicMock()
        mock_arg.name = "input"
        mock_arg.alias_info = None
        mock_schema.arguments = [mock_arg]

        # Create NPU tensor
        tensor = torch.randn(10, device='npu')

        handler.parse_inputs(mock_schema, (tensor,), {}, is_factory=False)

        self.assertIn(tensor.data_ptr(), handler.dataptrs_read)


class TestMissingRecordStreamError(TestCase):
    """Test the MissingRecordStreamError class."""

    def test_error_message(self):
        """Test that error message contains useful information."""
        import traceback

        stack = traceback.StackSummary.extract(
            traceback.walk_stack(None), lookup_lines=False
        )

        access = csan.Access(
            type=csan.AccessType.READ,
            seq_num=1,
            stream=2,
            operator="aten::add",
            aliases=["other"],
            is_output=False,
            stack_trace=stack,
        )

        error = MissingRecordStreamError(
            data_ptr=0x1000,
            allocation_stack_trace=None,
            allocation_stream=1,
            usage_stream=2,
            usage_access=access,
            recorded_streams=set(),
        )

        error_str = str(error)
        self.assertIn("missing record_stream", error_str)
        self.assertIn("0x1000", error_str)
        self.assertIn("stream 2", error_str)
        self.assertIn("stream 1", error_str)


if __name__ == "__main__":
    run_tests()
