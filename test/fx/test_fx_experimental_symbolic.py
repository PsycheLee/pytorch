# Owner(s): ["module: fx"]
"""
Test PyTorch FX symbolic shapes APIs compatibility across PyTorch 2.7-2.11 versions.
This test verifies:
- compute_unbacked_bindings
- constrain_range
- constrain_unify
- ConvertIntKey
- ConvertIntKey.get
"""

import sys
import unittest

import torch
import torch.fx.experimental.symbolic_shapes as symbolic_shapes


def _npu_available() -> bool:
    """Check if NPU is available."""
    return hasattr(torch, "npu") and torch.npu.is_available()


class TestSymbolicShapesNPU(unittest.TestCase):
    """Test symbolic shapes APIs on NPU environment."""

    @unittest.skipUnless(_npu_available(), "requires NPU")
    def test_compute_unbacked_bindings_npu(self):
        """Test compute_unbacked_bindings with NPU tensor input."""
        x = torch.randn(2, 3).npu()
        result = symbolic_shapes.compute_unbacked_bindings(None, x)
        self.assertTrue(result is None or isinstance(result, dict))

    @unittest.skipUnless(_npu_available(), "requires NPU")
    def test_compute_unbacked_bindings_npu_context(self):
        """Test compute_unbacked_bindings in NPU device context."""
        with torch.npu.device(0):
            x = torch.randn(4, 5).npu()
            result = symbolic_shapes.compute_unbacked_bindings(None, x)
            self.assertTrue(result is None or isinstance(result, dict))

    def test_constrain_range_importable(self):
        """Test constrain_range API is importable and has correct signature."""
        self.assertTrue(hasattr(symbolic_shapes, "constrain_range"))
        import inspect

        self.assertGreaterEqual(
            len(inspect.signature(symbolic_shapes.constrain_range).parameters), 1
        )

    def test_constrain_unify_importable(self):
        """Test constrain_unify API is importable and has correct signature."""
        self.assertTrue(hasattr(symbolic_shapes, "constrain_unify"))
        import inspect

        self.assertGreaterEqual(
            len(inspect.signature(symbolic_shapes.constrain_unify).parameters), 2
        )

    @unittest.skipUnless(_npu_available(), "requires NPU")
    def test_convert_int_key_singleton(self):
        """Test ConvertIntKey singleton pattern."""
        cik1 = symbolic_shapes.ConvertIntKey()
        cik2 = symbolic_shapes.ConvertIntKey()
        self.assertIsInstance(cik1, type(cik2))

    @unittest.skipUnless(_npu_available(), "requires NPU")
    def test_convert_int_key_get_bool(self):
        """Test ConvertIntKey.get with boolean inputs."""
        cik = symbolic_shapes.ConvertIntKey()
        self.assertIsNotNone(cik.get(True))
        self.assertIsNotNone(cik.get(False))

    @unittest.skipUnless(_npu_available(), "requires NPU")
    def test_convert_int_key_get_npu_derived(self):
        """Test ConvertIntKey.get with NPU tensor derived booleans."""
        cik = symbolic_shapes.ConvertIntKey()
        x = torch.tensor([1, 2, 3]).npu()

        bool_eq = bool((x[0] == x[0]).item())
        bool_ne = bool((x[0] != x[1]).item())
        bool_gt = bool((x[1] > x[0]).item())

        self.assertIsNotNone(cik.get(bool_eq))
        self.assertIsNotNone(cik.get(bool_ne))
        self.assertIsNotNone(cik.get(bool_gt))

    @unittest.skipUnless(_npu_available(), "requires NPU")
    def test_convert_int_key_npu_context(self):
        """Test ConvertIntKey in NPU device context."""
        with torch.npu.device(0):
            cik = symbolic_shapes.ConvertIntKey()
            self.assertIsNotNone(cik.get(True))

    def test_api_importable(self):
        """Test that all APIs are importable."""
        self.assertIsNotNone(symbolic_shapes)
        self.assertTrue(hasattr(symbolic_shapes, "compute_unbacked_bindings"))
        self.assertTrue(hasattr(symbolic_shapes, "constrain_range"))
        self.assertTrue(hasattr(symbolic_shapes, "constrain_unify"))


class TestSymbolicShapesMultiVersion(unittest.TestCase):
    """Test symbolic shapes APIs compatibility across PyTorch versions."""

    def test_version_compatibility(self):
        """Test APIs work across different PyTorch versions."""
        x = torch.randn(2, 3)
        result = symbolic_shapes.compute_unbacked_bindings(None, x)
        self.assertTrue(result is None or isinstance(result, dict))


def run_tests():
    """Run all tests."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(TestSymbolicShapesNPU))
    suite.addTests(loader.loadTestsFromTestCase(TestSymbolicShapesMultiVersion))
    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    sys.exit(run_tests())
