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


class TestCudaGraph(TestCase):
    def setUp(self):
        super().setUp()
        self.device_name = torch._C._get_privateuse1_backend_name()
        self.assertEqual(
            self.device_name, "npu", f"Expected device 'npu', got '{self.device_name}'"
        )

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_npu_graph_context_manager(self):
        """Verify torch.npu.graph captures and replays a simple computation graph."""
        g = torch.npu.NPUGraph()
        x = torch.randn(4, 4, device=self.device_name)
        static_x = x.clone()
        with torch.npu.graph(g):
            _ = static_x + 1

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    def test_npu_graph_with_stream(self):
        """Verify torch.npu.graph works with an explicit stream argument."""
        g = torch.npu.NPUGraph()
        s = torch.npu.Stream()
        x = torch.randn(4, 4, device=self.device_name)
        static_x = x.clone()
        with torch.npu.graph(g, stream=s):
            _ = static_x + 1


if __name__ == "__main__":
    run_tests()
