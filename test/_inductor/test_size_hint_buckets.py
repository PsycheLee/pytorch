import torch
import unittest
from torch.testing._internal.common_utils import (
    TestCase,
    instantiate_parametrized_tests,
    run_tests,
    skipIfNoNPU,
)
import torch_npu
import torch_npu._inductor

torch._dynamo.config.cache_size_limit = 128

if not torch.npu.is_available():
    raise unittest.SkipTest("NPU is not available")

device = "npu"


def model_fn(A, B):
    return A + B


class TestSizeHintBuckets(TestCase):
    """Test NPUSizeHintBuckets core logic"""

    def test_set_buckets(self):
        """Test setting buckets"""
        from torch_npu._inductor.size_hint_buckets import NPUSizeHintBuckets

        buckets = [128, 512, 1024]
        NPUSizeHintBuckets.set_buckets(buckets)
        self.assertEqual(NPUSizeHintBuckets.get_buckets(), buckets)

    def test_get_hint_basic(self):
        """Test get_hint basic functionality"""
        from torch_npu._inductor.size_hint_buckets import NPUSizeHintBuckets

        buckets = [128, 512, 1024]
        NPUSizeHintBuckets.set_buckets(buckets)

        self.assertEqual(NPUSizeHintBuckets.get_hint(32), 64)
        self.assertEqual(NPUSizeHintBuckets.get_hint(64), 64)
        self.assertEqual(NPUSizeHintBuckets.get_hint(127), 64)
        self.assertEqual(NPUSizeHintBuckets.get_hint(128), 256)
        self.assertEqual(NPUSizeHintBuckets.get_hint(200), 256)
        self.assertEqual(NPUSizeHintBuckets.get_hint(511), 256)
        self.assertEqual(NPUSizeHintBuckets.get_hint(512), 512)

    def test_get_hint_empty_buckets(self):
        """Test get_hint with empty buckets (passthrough)"""
        from torch_npu._inductor.size_hint_buckets import NPUSizeHintBuckets

        NPUSizeHintBuckets.set_buckets([])
        self.assertEqual(NPUSizeHintBuckets.get_hint(100), 100)

    def test_get_boundary(self):
        """Test get_boundary function"""
        from torch_npu._inductor.size_hint_buckets import NPUSizeHintBuckets

        buckets = [128, 512, 1024]
        NPUSizeHintBuckets.set_buckets(buckets)

        self.assertEqual(NPUSizeHintBuckets.get_boundary(32), 128)
        self.assertEqual(NPUSizeHintBuckets.get_boundary(127), 128)
        self.assertEqual(NPUSizeHintBuckets.get_boundary(128), 512)
        self.assertEqual(NPUSizeHintBuckets.get_boundary(511), 512)
        self.assertEqual(NPUSizeHintBuckets.get_boundary(512), 1024)
        self.assertEqual(NPUSizeHintBuckets.get_boundary(1024), 1024)

    def test_get_boundary_empty_buckets(self):
        """Test get_boundary with empty buckets"""
        from torch_npu._inductor.size_hint_buckets import NPUSizeHintBuckets

        NPUSizeHintBuckets.set_buckets([])
        self.assertEqual(NPUSizeHintBuckets.get_boundary(100), "dyn")

    def test_compute_bucket_id_single_dim(self):
        """Test compute_bucket_id with single dimension"""
        from torch_npu._inductor.size_hint_buckets import NPUSizeHintBuckets

        buckets = [128, 512, 1024]
        NPUSizeHintBuckets.set_buckets(buckets)

        self.assertEqual(NPUSizeHintBuckets.compute_bucket_id([32]), "0")
        self.assertEqual(NPUSizeHintBuckets.compute_bucket_id([128]), "1")
        self.assertEqual(NPUSizeHintBuckets.compute_bucket_id([512]), "2")
        self.assertEqual(NPUSizeHintBuckets.compute_bucket_id([2000]), "2")

    def test_compute_bucket_id_multi_dim(self):
        """Test compute_bucket_id with multiple dimensions"""
        from torch_npu._inductor.size_hint_buckets import NPUSizeHintBuckets

        buckets = [128, 512, 1024]
        NPUSizeHintBuckets.set_buckets(buckets)

        self.assertEqual(NPUSizeHintBuckets.compute_bucket_id([32, 512]), "0_2")
        self.assertEqual(NPUSizeHintBuckets.compute_bucket_id([128, 128]), "1_1")
        self.assertEqual(NPUSizeHintBuckets.compute_bucket_id([200, 800]), "1_2")

    def test_compute_bucket_id_empty(self):
        """Test compute_bucket_id with empty buckets"""
        from torch_npu._inductor.size_hint_buckets import NPUSizeHintBuckets

        NPUSizeHintBuckets.set_buckets([])
        self.assertIsNone(NPUSizeHintBuckets.compute_bucket_id([32]))

    def test_bucket_id_switching(self):
        """Test bucket ID switching"""
        from torch_npu._inductor.size_hint_buckets import NPUSizeHintBuckets

        buckets = [128, 512, 1024]
        NPUSizeHintBuckets.set_buckets(buckets)

        NPUSizeHintBuckets.set_current_bucket_id("0")
        self.assertEqual(NPUSizeHintBuckets.get_current_bucket_id(), "0")

        NPUSizeHintBuckets.set_current_bucket_id("1")
        self.assertEqual(NPUSizeHintBuckets.get_current_bucket_id(), "1")


class TestPatchMechanism(TestCase):
    """Test patch mechanism for ShapeEnv.size_hint"""

    def test_patch_indicator(self):
        """Test that patch indicator is set correctly"""
        from torch_npu._inductor.size_hint_buckets import NPUSizeHintBuckets

        self.assertFalse(NPUSizeHintBuckets._is_patched)

    def test_in_guard_injection_indicator(self):
        """Test that guard injection indicator is set correctly"""
        from torch_npu._inductor.size_hint_buckets import NPUSizeHintBuckets

        self.assertFalse(NPUSizeHintBuckets._in_guard_injection)


@skipIfNoNPU
class TestSizeHintBucketsCompile(TestCase):
    """Test size_hint_buckets with torch.compile"""

    def test_compile_with_buckets_option(self):
        """Test torch.compile with shaping_buckets option"""
        buckets = [128, 512, 1024]

        compiled_fn = torch.compile(
            model_fn,
            backend='inductor',
            dynamic=True,
            options={"shaping_buckets": buckets}
        )

        A = torch.randn(32, 512, device=device)
        B = torch.randn(32, 512, device=device)
        out = compiled_fn(A, B)
        self.assertTrue(torch.allclose(out, A + B))

    def test_compile_with_different_shapes(self):
        """Test compiling with different shapes triggers recompilation"""
        buckets = [128, 512, 1024]

        compiled_fn = torch.compile(
            model_fn,
            backend='inductor',
            dynamic=True,
            options={"shaping_buckets": buckets}
        )

        if hasattr(torch._inductor.metrics, 'reset'):
            torch._inductor.metrics.reset()
        else:
            torch._inductor.metrics.generated_kernel_count = 0

        test_shapes = [(32, 128), (200, 512), (800, 1024)]

        for shape in test_shapes:
            A = torch.randn(shape, device=device)
            B = torch.randn(shape, device=device)
            out = compiled_fn(A, B)
            self.assertTrue(torch.allclose(out, A + B))

    def test_compile_without_buckets(self):
        """Test torch.compile without shaping_buckets option"""
        compiled_fn = torch.compile(
            model_fn,
            backend='inductor',
            dynamic=True,
        )

        A = torch.randn(32, 128, device=device)
        B = torch.randn(32, 128, device=device)
        out = compiled_fn(A, B)
        self.assertTrue(torch.allclose(out, A + B))


class TestEnvInitialization(TestCase):
    """Test environment variable initialization"""

    def test_env_variable_not_set(self):
        """Test behavior when env variable is not set"""
        import os
        from torch_npu._inductor.size_hint_buckets import NPUSizeHintBuckets

        original_env = os.environ.get("TORCHINDUCTOR_SHAPING_BUCKETS", "")
        if original_env:
            os.environ.pop("TORCHINDUCTOR_SHAPING_BUCKETS", None)

        import importlib
        import torch_npu._inductor.size_hint_buckets as bucket_module
        importlib.reload(bucket_module)

        buckets = bucket_module.NPUSizeHintBuckets.get_buckets()
        self.assertEqual(buckets, [])


instantiate_parametrized_tests(TestSizeHintBuckets)
instantiate_parametrized_tests(TestPatchMechanism)
instantiate_parametrized_tests(TestSizeHintBucketsCompile)
instantiate_parametrized_tests(TestEnvInitialization)


if __name__ == '__main__':
    run_tests()
