# test_stft_default.py
import torch
from torch.testing._internal.common_utils import (
    run_tests,
    parametrize,
    instantiate_parametrized_tests,
)
from testutils import TestUtils
from torch._inductor.utils import run_and_get_code


import torch_npu


class TestStftDefault(TestUtils):
    @parametrize("shape", [(3, 10)])
    @parametrize("dtype", [torch.float32])
    def test_stft(self, shape, dtype):
        x = torch.randn(shape, dtype=dtype, device="npu")
        window = torch.ones(4, dtype=dtype, device="npu")

        def fn(x, window):
            return torch.ops.aten.stft.default(
                x,
                n_fft=4,
                hop_length=1,
                win_length=4,
                window=window,
                normalized=False,
                onesided=True,
                return_complex=True,
            )

        out_eager = fn(x, window)
        compiled_fn = torch.compile(fn, backend="inductor", dynamic=True)
        out_compiled, codes = run_and_get_code(compiled_fn, x, window)

        self.assertEqual(out_eager.real, out_compiled.real, atol=1e-3, rtol=1e-3)
        self.assertEqual(out_eager.imag, out_compiled.imag, atol=1e-3, rtol=1e-3)
        self.assertTrue('_fft_r2c.default' in codes[0])
        

instantiate_parametrized_tests(TestStftDefault)

if __name__ == "__main__":
    run_tests()