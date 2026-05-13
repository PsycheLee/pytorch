import unittest

import torch
from torch.testing._internal.common_utils import run_tests

import torch_npu
from testutils import TestUtils

try:
    import torch_npu._inductor  # noqa: F401

    HAS_NPU_INDUCTOR = True
except (ImportError, RuntimeError):
    HAS_NPU_INDUCTOR = False


def rng_state_roundtrip(x):
    state = torch.npu.get_rng_state()
    before = torch.rand_like(x)
    torch.npu.set_rng_state(state)
    after = torch.rand_like(x)
    return before, after


class TestNPURngStateCompile(TestUtils):
    @unittest.skipIf(
        not torch.npu.is_available() or not HAS_NPU_INDUCTOR,
        "requires npu inductor",
    )
    def test_get_set_rng_state_with_compile(self):
        torch.npu.set_device(0)
        x = torch.empty(16, device="npu")

        torch.npu.manual_seed(123)
        eager_before, eager_after = rng_state_roundtrip(x)
        eager_next = torch.rand_like(x)

        torch.npu.manual_seed(123)
        compiled_fn = torch.compile(rng_state_roundtrip, backend="inductor")
        compiled_before, compiled_after = compiled_fn(x)
        compiled_next = torch.rand_like(x)

        self.assertEqual(eager_before, eager_after)
        self.assertEqual(compiled_before, compiled_after)
        self.assertEqual(compiled_before, eager_before)
        self.assertEqual(compiled_next, eager_next)


if __name__ == "__main__":
    run_tests()
