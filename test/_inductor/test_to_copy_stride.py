import unittest

import torch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.testing._internal.common_utils import TestCase, run_tests

import torch_npu
from torch_npu.utils._npu_meta_registration import npu_patch_meta


RUN_NPU = torch.npu.is_available()


def _to_copy_strided_float32(x):
    return torch.ops.aten._to_copy.default(
        x,
        dtype=torch.float32,
        layout=torch.strided,
    )


@unittest.skipIf(not RUN_NPU, "requires npu")
class TestToCopyStride(TestCase):
    def _get_device(self):
        device_index = 2 if torch.npu.device_count() > 2 else 0
        return torch.device(f"npu:{device_index}")

    def test_to_copy_fake_stride_matches_runtime_stride(self):
        npu_patch_meta()

        device = self._get_device()
        source_stride = (6291456, 192, 393216, 1)
        sliced_shape = (4, 2048, 16, 64)
        contiguous_stride = (2097152, 1024, 64, 1)

        base_tensor = torch.empty((4, 2048, 16, 192), dtype=torch.float32, device=device)
        source = base_tensor.as_strided(
            size=(4, 2048, 16, 192),
            stride=source_stride,
        )
        self.assertEqual(source.stride(), source_stride)

        fake_mode = FakeTensorMode()
        with fake_mode:
            fake_source = fake_mode.from_tensor(source)
            fake_sliced = torch.ops.aten.slice.Tensor(fake_source, 3, 128, 192)

            self.assertEqual(fake_sliced.shape, sliced_shape)
            self.assertEqual(fake_sliced.stride(), source_stride)

            fake_copied = _to_copy_strided_float32(fake_sliced)
            self.assertEqual(fake_copied.shape, sliced_shape)
            self.assertEqual(fake_copied.stride(), contiguous_stride)

        real_sliced = torch.ops.aten.slice.Tensor(source, 3, 128, 192)
        self.assertEqual(real_sliced.shape, sliced_shape)
        self.assertEqual(real_sliced.stride(), source_stride)

        real_copied = _to_copy_strided_float32(real_sliced)
        self.assertEqual(real_copied.shape, sliced_shape)
        self.assertEqual(real_copied.stride(), contiguous_stride)

        compiled_to_copy = torch.compile(_to_copy_strided_float32, backend="inductor")
        compiled_copied = compiled_to_copy(real_sliced)
        self.assertEqual(compiled_copied.shape, sliced_shape)
        self.assertEqual(compiled_copied.stride(), contiguous_stride)


if __name__ == "__main__":
    run_tests()
