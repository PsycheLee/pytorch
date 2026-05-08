# Owner(s): ["module: tests"]

from torch.testing._internal.common_utils import load_tests, run_tests, TestCase
from torch.utils._triton import (
    has_triton,
    has_triton_package,
    has_triton_tma,
    has_triton_tma_device,
)


# load_tests from torch.testing._internal.common_utils is used to automatically filter tests for
# sharding on sandcastle. This line silences flake warnings
load_tests = load_tests  # noqa: PLW0127


class TestHasTriton(TestCase):
    def test_has_triton(self):
        if not has_triton_package():
            # no triton library found, skip test_has_triton
            return

        self.assertFalse(has_triton())
        self.assertFalse(has_triton_tma())
        self.assertFalse(has_triton_tma_device())

        from torch_npu.contrib import transfer_to_npu  # noqa: F401

        self.assertFalse(has_triton())
        self.assertFalse(has_triton_tma())
        self.assertFalse(has_triton_tma_device())


if __name__ == "__main__":
    run_tests()
