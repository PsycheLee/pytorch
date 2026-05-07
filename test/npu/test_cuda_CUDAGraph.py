# Owner(s): ["module: tests"]

import torch_npu  # noqa: F401

import torch


try:
    from torch_npu.testing.testcase import run_tests, TestCase
except ImportError:
    import sys
    import unittest
    from unittest import TestCase

    def run_tests():
        unittest.main(argv=sys.argv)


class TestCudaCUDAGraph(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = torch._C._get_privateuse1_backend_name()
        self.assertEqual(
            self.device_name, "npu", f"Expected device 'npu', got '{self.device_name}'"
        )

    
    def test_npu_create_npugraph(self):
        """Verify NPUGraph instance can be created without error."""
        g = torch.npu.NPUGraph()
        self.assertIsInstance(g, torch.npu.NPUGraph)

    def test_npu_enable_debug_mode(self):
        """Verify enable_debug_mode does not raise."""
        g = torch.npu.NPUGraph()
        g.enable_debug_mode()

    def test_npu_debug_dump(self):
        """Verify debug_dump writes to a temp directory without error."""
        import os
        import tempfile

        g = torch.npu.NPUGraph()
        g.enable_debug_mode()
        with tempfile.TemporaryDirectory() as tmpdir:
            g.debug_dump(os.path.join(tmpdir, "graph_debug"))

    def test_npu_pool_attribute(self):
        """Verify pool property is accessible (may be None initially)."""
        g = torch.npu.NPUGraph()
        _ = g.pool

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_npu_capture_and_replay(self):
        """Verify capture_begin, capture_end, and replay workflow completes."""
        g = torch.npu.NPUGraph()
        x = torch.randn(4, 4, device=self.device_name)
        static_x = x.clone()
        # Capture a simple addition graph on a separate stream
        with torch.npu.stream(torch.npu.Stream()):
            g.capture_begin()
            _ = static_x + 1
            g.capture_end()
        g.replay()

    def test_npu_reset(self):
        """Verify reset clears graph state without error."""
        g = torch.npu.NPUGraph()
        g.reset()


if __name__ == "__main__":
    run_tests()
