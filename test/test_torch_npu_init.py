# Owner(s): ["module: unknown"]
import json
import os
import statistics
import subprocess
import sys
import textwrap

from torch_npu.testing.testcase import run_tests, TestCase


class TestTorchNpuBootstrap(TestCase):
    def _run_python(self, code: str, *, optional: bool = False):
        proc = subprocess.run(
            [sys.executable, "-c", textwrap.dedent(code)],
            text=True,
            capture_output=True,
            env=os.environ.copy(),
        )

        if proc.returncode == 0:
            return

        message = (
            f"subprocess failed with return code {proc.returncode}\n"
            f"stdout:\n{proc.stdout}\n"
            f"stderr:\n{proc.stderr}"
        )

        if optional:
            self.skipTest(message)

        self.fail(message)

    def _skip_runtime_init_if_needed(self):
        if os.environ.get("SKIP_TORCH_NPU_RUNTIME_INIT_TESTS", "0") == "1":
            self.skipTest(
                "runtime init test skipped by SKIP_TORCH_NPU_RUNTIME_INIT_TESTS=1"
            )

    def _measure_import_ms(self, repeat: int = 5):
        code = """
        import time

        start = time.perf_counter()
        import torch_npu  # noqa: F401
        print((time.perf_counter() - start) * 1000)
        """

        samples = []
        for _ in range(repeat):
            proc = subprocess.run(
                [sys.executable, "-c", textwrap.dedent(code)],
                text=True,
                capture_output=True,
                env=os.environ.copy(),
            )
            if proc.returncode != 0:
                self.fail(
                    "import performance subprocess failed with return code "
                    f"{proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
                )
            samples.append(float(proc.stdout.strip().splitlines()[-1]))

        return {
            "samples_ms": samples,
            "median_ms": statistics.median(samples),
        }

    def test_01_import_torch_npu(self):
        self._run_python(
            """
            import torch_npu
            """
        )

    def test_02_import_torch_then_torch_npu(self):
        self._run_python(
            """
            import torch
            import torch_npu
            """
        )

    def test_03_import_torch_npu_then_torch(self):
        self._run_python(
            """
            import torch_npu
            import torch
            """
        )

    def test_04_torch_npu_registered(self):
        self._run_python(
            """
            import torch
            import torch_npu

            assert hasattr(torch, "npu"), "torch.npu is not registered"
            assert torch.npu is torch_npu.npu
            """
        )

    def test_05_privateuse1_tensor_module_npu_methods(self):
        self._run_python(
            """
            import torch
            import torch_npu

            assert hasattr(torch.Tensor, "npu"), "torch.Tensor.npu is missing"
            assert hasattr(torch.nn.Module, "npu"), "torch.nn.Module.npu is missing"
            """
        )

    def test_06_c_extension_children_ready(self):
        self._run_python(
            """
            import torch_npu
            import torch_npu._C as C

            required = [
                "_profiler",
                "_distributed_c10d",
                "_cd",
                "_logging",
                "_flops_count",
            ]

            for name in required:
                assert hasattr(C, name), f"torch_npu._C.{name} is missing"

            # RPC child is optional, depending on build.
            hasattr(C, "_distributed_rpc")

            # AFD must not be a torch_npu._C child. Old behavior exposes AFD
            # through the Python module torch_npu._afd.
            assert hasattr(C, "_afd") is False
            """
        )

    def test_07_npu_python_submodules_mounted(self):
        self._run_python(
            """
            import torch_npu
            import torch_npu.npu
            import torch_npu.npu.aclnn

            assert torch_npu.npu is not None
            assert torch_npu.npu.aclnn is not None
            """
        )

    def test_08_dynamo_npu_device_interface(self):
        self._run_python(
            """
            import torch_npu
            from torch._dynamo.device_interface import get_interface_for_device
            from torch._dynamo.backends.registry import _BACKENDS

            iface = get_interface_for_device("npu")
            assert iface is not None

            assert "npu" in _BACKENDS, "npu dynamo backend is not registered"
            assert "npugraph_ex" in _BACKENDS, (
                "npugraph_ex dynamo backend is not registered"
            )
            """
        )

    def test_09_inductor_lightweight_device_op_override(self):
        self._run_python(
            """
            import torch_npu
            from torch._inductor.codegen.common import device_op_overrides_dict

            assert "npu" in device_op_overrides_dict
            assert device_op_overrides_dict.get("npu") is not None
            """
        )

    def test_09_01_init_registry_dependencies_importable(self):
        self._run_python(
            """
            import torch_npu
            from torch_npu.utils._inductor import _inductor_register_device_op_overrides

            assert callable(_inductor_register_device_op_overrides)
            """
        )

    def test_10_import_should_not_trigger_npu_lazy_init(self):
        self._run_python(
            """
            import torch
            import torch_npu

            assert torch_npu.npu.is_initialized() is False, (
                "import torch_npu unexpectedly triggered NPU lazy init"
            )

            # These query APIs should not force full NPU runtime lazy init.
            torch.npu.is_available()
            torch.npu.device_count()

            assert torch_npu.npu.is_initialized() is False, (
                "availability query unexpectedly triggered NPU lazy init"
            )
            """
        )

    def test_11_runtime_npu_api_should_trigger_lazy_init(self):
        self._skip_runtime_init_if_needed()
        self._run_python(
            """
            import sys
            import torch_npu

            assert torch_npu.npu.is_initialized() is False

            if torch_npu.npu.device_count() <= 0:
                sys.exit(0)

            torch_npu.npu.get_device_properties(0)

            assert torch_npu.npu.is_initialized() is True, (
                "runtime NPU API did not trigger lazy init"
            )
            """
        )

    def test_12_explicit_torch_npu_npu_init(self):
        self._skip_runtime_init_if_needed()
        self._run_python(
            """
            import torch_npu

            assert torch_npu.npu.is_initialized() is False

            torch_npu.npu.init()

            assert torch_npu.npu.is_initialized() is True
            """
        )

    def test_13_distributed_backend_registration(self):
        self._run_python(
            """
            import torch_npu
            import torch.distributed as dist

            assert "hccl" in dist.Backend.backend_list
            assert "lccl" in dist.Backend.backend_list
            """
        )

    def test_14_rpc_backend_registration(self):
        self._run_python(
            """
            import torch_npu
            import torch.distributed.rpc as rpc

            names = [
                name for name in dir(rpc.BackendType)
                if "NPU" in name or "TENSORPIPE" in name
            ]

            assert hasattr(rpc, "BackendType")
            assert "NPU_TENSORPIPE" in names
            """,
            optional=True,
        )

    def test_15_dtensor_import(self):
        self._run_python(
            """
            import torch_npu
            import torch.distributed.tensor
            """
        )

    def test_15_01_master_init_side_effect_modules(self):
        self._run_python(
            """
            import sys
            import torch_npu

            expected_loaded = [
                "torch_npu.npu",
                "torch_npu.npu.amp",
                "torch_npu.npu.aclnn",
                "torch_npu.optim",
                "torch_npu.dynamo",
                "torch_npu._logging",
                "torch_npu._afd",
                "torch_npu.profiler",
                "torch_npu.distributed",
                "torch_npu.distributed.rpc",
                "torch_npu.op_plugin",
                "torch_npu.op_plugin.meta",
                "torch_npu.op_plugin.meta._meta_registrations",
                "torch_npu.utils._dynamo",
                "torch_npu.utils._inductor",
                "torch_npu.utils.custom_ops",
                "torch_npu.utils.patch_getenv",
            ]

            missing = [name for name in expected_loaded if name not in sys.modules]
            assert not missing, f"init side-effect modules missing: {missing}"

            assert hasattr(torch_npu, "npu")
            assert hasattr(torch_npu, "optim")
            assert hasattr(torch_npu, "dynamo")
            assert hasattr(torch_npu, "_afd")
            assert hasattr(torch_npu, "profiler")
            assert hasattr(torch_npu, "op_plugin")
            assert hasattr(torch_npu, "utils")
            assert hasattr(torch_npu.utils, "_dynamo")
            assert hasattr(torch_npu.utils, "_inductor")
            assert hasattr(torch_npu.utils, "custom_ops")
            """
        )

    def test_16_export_lazy_python_apis(self):
        self._run_python(
            """
            import torch_npu

            names = [
                "HiFloat8Tensor",
                "erase_stream",
                "matmul_checksum",
            ]

            for name in names:
                assert name in torch_npu.__all__, f"{name} is missing from __all__"
                assert name in dir(torch_npu), f"{name} is missing from dir(torch_npu)"
                assert name not in torch_npu.__dict__, (
                    f"{name} should not be cached before lazy access"
                )

                value = getattr(torch_npu, name)

                assert value is not None
                assert name in torch_npu.__dict__, (
                    f"{name} was not cached after lazy access"
                )
            """
        )

    def test_17_export_torch_ops_npu_apis(self):
        self._run_python(
            """
            import torch
            import torch_npu
            from torch_npu.utils.exposed_api import public_npu_functions

            available_public_ops = []
            missing_from_torch_npu = []
            missing_from_all = []
            missing_torch_alias = []

            for name in public_npu_functions:
                if not hasattr(torch.ops.npu, name):
                    continue

                available_public_ops.append(name)

                if not hasattr(torch_npu, name):
                    missing_from_torch_npu.append(name)

                if name not in torch_npu.__all__:
                    missing_from_all.append(name)

                if not hasattr(torch, name):
                    missing_torch_alias.append(name)

            assert available_public_ops, "no available public torch.ops.npu ops found"
            assert not missing_from_torch_npu, (
                f"some public ops are missing from torch_npu: "
                f"{missing_from_torch_npu[:20]}"
            )
            assert not missing_from_all, (
                f"some public ops are missing from torch_npu.__all__: "
                f"{missing_from_all[:20]}"
            )
            assert not missing_torch_alias, (
                f"some public ops are missing deprecated torch aliases: "
                f"{missing_torch_alias[:20]}"
            )
            """
        )

    def test_18_export_dtype_symbols(self):
        self._run_python(
            """
            import torch_npu
            import torch_npu._C as C

            dtype_names = [
                name
                for name in dir(C._cd.DType)
                if not name.startswith("_") and name not in ["_dir", "name"]
            ]

            missing = []
            mismatch = []

            for name in dtype_names:
                if not hasattr(torch_npu, name):
                    missing.append(name)
                    continue

                exported = getattr(torch_npu, name)
                source = getattr(C._cd.DType, name)

                # Do not use "is" here. Pybind/extension objects may not preserve
                # Python object identity across getattr calls.
                if exported != source and repr(exported) != repr(source):
                    mismatch.append((name, repr(exported), repr(source)))

            assert not missing, f"some DType symbols are missing from torch_npu: {missing}"
            assert not mismatch, (
                f"some DType symbols do not match torch_npu._C._cd.DType: "
                f"{mismatch[:10]}"
            )
            """
        )

    def test_19_repeated_import_torch_npu(self):
        self._run_python(
            """
            import torch_npu
            import torch_npu
            """
        )

    def test_20_asd_detector_compatibility_apis(self):
        self._run_python(
            """
            import sys
            import torch_npu
            import torch_npu.utils as utils
            import torch_npu.utils.asd_detector as asd_detector

            required_modules = [
                "torch_npu.utils._asd_detector",
                "torch_npu.utils.asd_detector",
            ]

            for module_name in required_modules:
                assert module_name in sys.modules, (
                    f"{module_name} is not loaded after import torch_npu"
                )

            required_apis = [
                "set_asd_loss_scale",
                "register_asd_hook",
            ]

            for api_name in required_apis:
                assert hasattr(utils, api_name), (
                    f"torch_npu.utils.{api_name} is missing"
                )
                assert hasattr(asd_detector, api_name), (
                    f"torch_npu.utils.asd_detector.{api_name} is missing"
                )

                utils_api = getattr(utils, api_name)
                detector_api = getattr(asd_detector, api_name)

                assert callable(utils_api), (
                    f"torch_npu.utils.{api_name} is not callable"
                )
                assert callable(detector_api), (
                    f"torch_npu.utils.asd_detector.{api_name} is not callable"
                )

                assert utils_api is detector_api, (
                    f"torch_npu.utils.{api_name} is not the same object as "
                    f"torch_npu.utils.asd_detector.{api_name}"
                )
            """
        )

    def test_21_afd_compatibility_behavior(self):
        self._run_python(
            """
            import sys
            import torch_npu
            import torch_npu._C as C
            import torch_npu._afd

            assert hasattr(C, "_afd") is False
            assert "torch_npu._afd" in sys.modules
            assert "torch_npu._C._afd" not in sys.modules

            try:
                import torch_npu._C._afd  # noqa: F401
                raise AssertionError("import torch_npu._C._afd should fail")
            except ModuleNotFoundError:
                pass

            afd_ops = [
                "attention_worker_scheduler_",
                "attention_worker_scheduler",
                "ffn_worker_scheduler_",
                "ffn_worker_scheduler",
            ]

            for name in afd_ops:
                assert hasattr(torch_npu._afd, name), (
                    f"torch_npu._afd.{name} is missing"
                )
            """
        )

    def test_22_distributed_import_time_behavior(self):
        self._run_python(
            """
            import sys
            import torch_npu

            expected_loaded = [
                "torch_npu.distributed.rendezvous",
                "torch_npu.distributed.tensor",
            ]

            expected_not_loaded = [
                "torch_npu.distributed.nn",
                "torch_npu.distributed.nn.functional",
            ]

            for name in expected_loaded:
                assert name in sys.modules, f"{name} should be loaded after import torch_npu"

            for name in expected_not_loaded:
                assert name not in sys.modules, f"{name} should not be eagerly loaded"
            """
        )

    def test_23_distributed_patch_behavior(self):
        self._run_python(
            """
            import sys
            import torch
            import torch_npu
            import torch.distributed as dist
            import torch.distributed.distributed_c10d as c10d
            import torch.distributed.launcher.api as launcher_api
            from torch.distributed.fsdp import sharded_grad_scaler
            from torch.distributed.fsdp._fully_shard import _fsdp_collectives
            from torch.distributed.fsdp._fully_shard._fsdp_param_group import (
                FSDPParamGroup,
            )
            from torch_npu.distributed.fsdp._add_fsdp_patch import (
                _patched_finalize_backward,
                _patched_get_param_all_gather_inputs,
                _patched_all_gather_copy_in,
            )
            from torch_npu.npu.amp.sharded_grad_scaler import _ShardedGradScaler

            # Importing PyTorch's torch.distributed.nn.functional must not eagerly
            # import torch_npu.distributed.nn.functional.
            assert "torch_npu.distributed.nn.functional" not in sys.modules

            # 1. Internal replacements.
            assert torch._C._distributed_c10d._verify_params_across_processes is (
                torch_npu.distributed._verify_params_across_processes
            )

            assert torch._C._distributed_c10d.ProcessGroup._get_sequence_number_for_group is (
                torch_npu.distributed.distributed_c10d._hccl_get_sequence_number_for_group
            )

            assert c10d._add_ephemeral_timeout_for_all_pgs is (
                torch_npu.distributed.distributed_c10d._hccl_add_ephemeral_timeout_for_all_pgs
            )

            # 2. Public API aliases.
            assert dist.batch_isend_irecv is (
                torch_npu.distributed.distributed_c10d._batch_isend_irecv
            )
            assert c10d.batch_isend_irecv is (
                torch_npu.distributed.distributed_c10d._batch_isend_irecv
            )

            assert dist.gather is torch_npu.distributed.distributed_c10d._gather
            assert c10d.gather is torch_npu.distributed.distributed_c10d._gather

            assert dist.gather_object is torch_npu.distributed.distributed_c10d._gather_object
            assert c10d.gather_object is torch_npu.distributed.distributed_c10d._gather_object

            assert dist.is_hccl_available is torch_npu.distributed.is_hccl_available
            assert dist.reinit_process_group is torch_npu.distributed.reinit_process_group

            # 3. Wrapped functions.
            assert callable(c10d.rendezvous)
            assert callable(launcher_api._get_addr_and_port)

            # 4. FSDP/NPU compatibility patches.
            assert sharded_grad_scaler.ShardedGradScaler is _ShardedGradScaler
            assert FSDPParamGroup.finalize_backward is _patched_finalize_backward
            assert _fsdp_collectives._get_param_all_gather_inputs is (
                _patched_get_param_all_gather_inputs
            )
            assert torch.ops.fsdp.all_gather_copy_in is _patched_all_gather_copy_in
            assert torch.ops.fsdp.all_gather_copy_in.default is (
                _patched_all_gather_copy_in
            )
            """
        )

    def test_24_op_plugin_registration_side_effects(self):
        self._run_python(
            """
            import sys
            import torch_npu

            required = [
                "torch_npu.op_plugin",
                "torch_npu.op_plugin.meta",
                "torch_npu.op_plugin.meta._meta_registrations",
                "torch_npu._op_plugin_docs",
            ]

            for name in required:
                assert name in sys.modules, f"{name} should be loaded"

            assert not hasattr(torch_npu, "_op_plugin_docs")
            """
        )

    def test_25_patch_getenv_import_time_patch(self):
        self._run_python(
            """
            import os
            import torch_npu
            import torch_npu.utils.patch_getenv as patch_getenv

            assert os.getenv is patch_getenv._patched_getenv
            assert os.environ.get is patch_getenv._patched_environ_get
            """
        )

    def test_26_import_performance(self):
        if os.environ.get("TORCH_NPU_IMPORT_PERF_TEST", "0") != "1":
            self.skipTest("set TORCH_NPU_IMPORT_PERF_TEST=1 to run import perf test")

        result = self._measure_import_ms()
        baseline_ms = os.environ.get("TORCH_NPU_IMPORT_PERF_BASELINE_MS")
        if baseline_ms is None:
            print("torch_npu import performance:", json.dumps(result, sort_keys=True))
            return

        baseline_ms = float(baseline_ms)
        max_ratio = float(os.environ.get("TORCH_NPU_IMPORT_PERF_MAX_RATIO", "1.10"))
        max_extra_ms = float(
            os.environ.get("TORCH_NPU_IMPORT_PERF_MAX_EXTRA_MS", "200")
        )
        threshold_ms = max(baseline_ms * max_ratio, baseline_ms + max_extra_ms)

        self.assertLessEqual(
            result["median_ms"],
            threshold_ms,
            (
                f"torch_npu import median {result['median_ms']:.2f} ms exceeds "
                f"threshold {threshold_ms:.2f} ms; result={result}"
            ),
        )


if __name__ == "__main__":
    run_tests()
