# Owner(s): ["module: inductor"]
import math
import os
from typing import Callable, List, Optional

import torch
from testutils import TestUtils
from torch._inductor import config
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests, parametrize, run_tests)

import torch_npu

_CATLASS_DIR = os.path.join(os.path.dirname(__file__), "../../third_party/catlass")


class NpuConfigPatch:
    def __init__(self, kwargs):
        self.kwargs = kwargs
        self.old_cfgs = {}
        self.old_envs = {}

    def __enter__(self):
        from torch_npu._inductor import config as npu_config

        for key, val in self.kwargs.items():
            _obj = npu_config
            keys = key.split(".")
            for k in keys[:-1]:
                _obj = getattr(_obj, k)

            env_name = f"TORCHINDUCTOR_NPU_{keys[-1].upper()}"
            self.old_envs[env_name] = os.environ.get(env_name)

            old_val = getattr(_obj, keys[-1], None)
            setattr(_obj, keys[-1], val)
            if isinstance(val, bool):
                os.environ[env_name] = "1" if val else "0"
            elif val is None:
                os.environ[env_name] = ""
            else:
                os.environ[env_name] = str(val)

            self.old_cfgs[keys[-1]] = (_obj, old_val)

    def __exit__(self, exc_type, exc_value, traceback):
        # restore env
        for env_name, old_val in self.old_envs.items():
            if old_val is None:
                os.environ.pop(env_name, None)
            else:
                os.environ[env_name] = old_val

        # restore npu_config
        for key, pair in self.old_cfgs.items():
            setattr(pair[0], key, pair[1])

    @staticmethod
    def patch_npu_config(kwargs):
        return NpuConfigPatch(kwargs)


class TestCatlassBackend(TestUtils):

    @staticmethod
    def mm_assert_close(actual, golden):
        mask = golden.abs() < 1.0
        tmpatol = tmprtol = 2**-6

        torch.testing.assert_close(actual[mask], golden[mask], atol=tmpatol, rtol=0)
        torch.testing.assert_close(actual[~mask], golden[~mask], atol=0, rtol=tmprtol)

    def test_max_autotune_precompile(self):
        """
        Make sure autotuning mm in sub processes work without crashes.
        """

        def mm(a, b):
            return a @ b

        a = torch.randn(100, 10).npu().half()
        b = torch.randn(10, 100).npu().half()

        patch_npu_cfgs = {
            "npu.catlass_dir": _CATLASS_DIR,
            "npu.catlass_max_profiling_configs": 2,
        }

        with config.patch(
            {
                "max_autotune": True,
                "autotune_in_subproc": True,
                "max_autotune_gemm_backends": "CATLASS,ATen",
                "compile_threads": 4,
            }
        ), NpuConfigPatch.patch_npu_config(patch_npu_cfgs):
            Y_compiled = torch.compile(mm, dynamic=False)(a, b)
            Y = mm(a, b)
            self.mm_assert_close(Y_compiled, Y)

    @parametrize("dynamic", (False,))
    @parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
    @parametrize("max_autotune_gemm_backends", ("CATLASS", "ATen,CATLASS"))
    def test_max_autotune_catlass_backend_regular_mm(
        self,
        dtype: torch.dtype,
        dynamic: bool,
        max_autotune_gemm_backends: str,
    ):
        if max_autotune_gemm_backends == "CATLASS" and torch.version.hip:
            return

        def mm(a, b):
            return a @ b

        m, n, k = 128, 128, 16
        a = torch.randn((m, k), device="npu", dtype=dtype)
        b = torch.randn((k, n), device="npu", dtype=dtype)

        patch_npu_cfgs = {
            "npu.catlass_dir": _CATLASS_DIR,
            "npu.catlass_max_profiling_configs": 4,
        }

        with config.patch(
            {
                "max_autotune": True,
                "autotune_in_subproc": False,
                "max_autotune_gemm_backends": max_autotune_gemm_backends,
            }
        ), NpuConfigPatch.patch_npu_config(patch_npu_cfgs):
            Y_compiled = torch.compile(mm, dynamic=dynamic)(a, b)
            Y = mm(a, b)
            self.mm_assert_close(Y_compiled, Y)

    @parametrize("dynamic", (False,))
    @parametrize("dtype", (torch.float32, torch.float16, torch.bfloat16))
    @parametrize("max_autotune_gemm_backends", ("CATLASS", "ATen,CATLASS"))
    def test_max_autotune_catlass_backend_simple_bmm(
        self,
        dtype: torch.dtype,
        dynamic: bool,
        max_autotune_gemm_backends: str,
    ):
        if max_autotune_gemm_backends == "CATLASS" and torch.version.hip:
            return

        def bmm(a, b):
            return torch.bmm(a, b)

        batch_size = 10
        m, n, k = 256, 256, 32
        a = torch.randn((batch_size, m, k), device="npu", dtype=dtype)
        b = torch.randn((batch_size, k, n), device="npu", dtype=dtype)

        patch_npu_cfgs = {
            "npu.catlass_dir": _CATLASS_DIR,
            "npu.catlass_max_profiling_configs": 4,
        }

        with config.patch(
            {
                "max_autotune": True,
                "autotune_in_subproc": False,
                "max_autotune_gemm_backends": max_autotune_gemm_backends,
            }
        ), NpuConfigPatch.patch_npu_config(patch_npu_cfgs):
            Y_compiled = torch.compile(bmm, dynamic=dynamic)(a, b)
            Y = bmm(a, b)
            self.mm_assert_close(Y_compiled, Y)

    @parametrize("dynamic", (False,))
    @parametrize("dtype", (torch.float16, torch.bfloat16, torch.float32))
    @parametrize("max_autotune_gemm_backends", ("CATLASS", "ATen,CATLASS"))
    def test_max_autotune_catlass_backend_addmm(
        self,
        dtype: torch.dtype,
        dynamic: bool,
        max_autotune_gemm_backends: str,
    ):
        if max_autotune_gemm_backends == "CATLASS" and torch.version.hip:
            return

        def addmm(x, a, b, alpha, beta):
            return torch.addmm(x, a, b, alpha=alpha, beta=beta)

        def compare_results(
            m: int, k: int, n: int, alpha: float, beta: float, x_shape: List[int]
        ) -> None:
            x = torch.randn(x_shape, device="npu", dtype=dtype)
            a = torch.randn((m, k), device="npu", dtype=dtype)
            b = torch.randn((k, n), device="npu", dtype=dtype)
            Y = addmm(x, a, b, alpha, beta)

            compiled_fn = torch.compile(addmm, dynamic=dynamic)
            Y_compiled = compiled_fn(x, a, b, alpha, beta)
            self.mm_assert_close(Y_compiled, Y)

        patch_npu_cfgs = {
            "npu.catlass_dir": _CATLASS_DIR,
            "npu.catlass_max_profiling_configs": 4,
        }

        with config.patch(
            {
                "max_autotune": True,
                "autotune_in_subproc": False,
                "max_autotune_gemm_backends": max_autotune_gemm_backends,
            }
        ), NpuConfigPatch.patch_npu_config(patch_npu_cfgs):
            # 1. GEMM template does not support bfloat16
            # 2. MatmulBias template has precision issue on bfloat16
            if dtype != torch.bfloat16:
                # No broadcast
                compare_results(4096, 2578, 2048, 2.0, 0.4, [4096, 2048])
                # Boardcast first dim (only support standard alpha & beta)
                compare_results(4096, 2578, 2048, 1.0, 1.0, [2048])

    def _test_max_autotune_catlass_gemm_autotune(
        self,
        max_autotune_gemm_backends: str = "CATLASS",
        fp16=True,
        mm: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        batch_size: Optional[int] = None,
    ):
        if batch_size is None:
            a = torch.randn(256, 32).npu()
            b = torch.randn(32, 256).npu()
        else:
            a = torch.randn(batch_size, 256, 32).npu()
            b = torch.randn(batch_size, 32, 256).npu()
        if fp16:
            a = a.half()
            b = b.half()

        patch_npu_cfgs = {
            "npu.catlass_dir": _CATLASS_DIR,
            "npu.catlass_max_profiling_configs": 4,
            "npu.catlass_use_gemm_autotune": True,
        }

        with config.patch(
            {
                "max_autotune": True,
                "autotune_in_subproc": False,
                "max_autotune_gemm_backends": max_autotune_gemm_backends,
            }
        ), NpuConfigPatch.patch_npu_config(patch_npu_cfgs):
            Y_compiled = torch.compile(mm)(a, b)
            Y = mm(a, b)
            self.mm_assert_close(Y_compiled, Y)

    @parametrize("fp16", (False, True))
    def test_max_autotune_catlass_regular_mm_autotune(self, fp16: bool):
        def mm(a, b):
            return a @ b

        self._test_max_autotune_catlass_gemm_autotune(fp16=fp16, mm=mm)

    @parametrize("fp16", (False, True))
    def test_max_autotune_catlass_simple_bmm_autotune(self, fp16: bool):
        def bmm(a, b):
            return torch.bmm(a, b)

        self._test_max_autotune_catlass_gemm_autotune(fp16=fp16, mm=bmm, batch_size=10)

    def _test_max_autotune_catlass_backend_epilogue_fusion(
        self,
        dynamic: bool = False,
        max_autotune_gemm_backends: str = "CATLASS",
        fp16: bool = True,
        mm: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        batch_size: Optional[int] = None,
    ):
        if batch_size is None:
            a = torch.randn(256, 32).npu()
            b = torch.randn(32, 256).npu()
        else:
            a = torch.randn(batch_size, 256, 32).npu()
            b = torch.randn(batch_size, 32, 256).npu()
        if fp16:
            a = a.half()
            b = b.half()
        
        patch_npu_cfgs = {
            "npu.catlass_dir": _CATLASS_DIR,
            "npu.catlass_max_profiling_configs": 4,
            "npu.catlass_use_gemm_autotune": False,
        }

        with config.patch(
            {
                "max_autotune": True,
                "autotune_in_subproc": False,
                "max_autotune_gemm_backends": max_autotune_gemm_backends,
                "compile_threads": 1,  # triton compilation works only with 1 compile thread
            }
        ), NpuConfigPatch.patch_npu_config(patch_npu_cfgs):
            Y_compiled = torch.compile(mm, dynamic=dynamic)(a, b)
            Y = mm(a, b)
            self.mm_assert_close(Y_compiled, Y)

    def test_max_autotune_catlass_backend_simple_fusion_fp16(self):
        def mm(a, b):
            return (a @ b) * 3.0
        
        self._test_max_autotune_catlass_backend_epilogue_fusion(
            fp16=True, mm=mm
        )

    def test_max_autotune_catlass_backend_chained_fusion_fp16(self):
        def mm(a, b):
            return (a @ b) * 3.3 - 1.234
        
        self._test_max_autotune_catlass_backend_epilogue_fusion(
            fp16=True, mm=mm
        )
    
    def test_max_autotune_catlass_backend_relu_fusion_fp16(self):
        def mm(a, b):
            return torch.nn.functional.relu((a @ b) * 3.3 - 1.234)
        
        self._test_max_autotune_catlass_backend_epilogue_fusion(
            fp16=True, mm=mm
        )

instantiate_parametrized_tests(TestCatlassBackend)


if __name__ == "__main__":
    run_tests()
