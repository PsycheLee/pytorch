import os
import tempfile
import unittest

import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests


@unittest.skipIf(not hasattr(torch, "npu") or not torch.npu.is_available(), "NPU is required")
class TestNPUTunableOp(TestCase):
    def setUp(self):
        self.t = torch.npu.tunable
        self.t.enable(False)
        self.t.unpatch_torch_ops()
        self.t.clear_results()
        self.t.clear_untuned()

    def tearDown(self):
        self.t.enable(False)
        self.t.unpatch_torch_ops()
        self.t.clear_results()
        self.t.clear_untuned()

    def test_control_plane_and_patch_context(self):
        self.t.enable(True)
        self.t.tuning_enable(True)
        self.t.record_untuned_enable(True)
        self.assertTrue(self.t.is_enabled())
        self.assertTrue(self.t.tuning_is_enabled())
        self.assertTrue(self.t.record_untuned_is_enabled())

        x = torch.randn(16, 32, device="npu:0", dtype=torch.float16)
        y = torch.randn(32, 8, device="npu:0", dtype=torch.float16)
        with self.t.patch():
            _ = torch.mm(x, y)
            torch.npu.synchronize()
        self.assertGreaterEqual(len(self.t.get_results()), 1)

    def test_offline_roundtrip(self):
        self.t.enable(True)
        self.t.tuning_enable(True)
        self.t.record_untuned_enable(True)
        self.t.set_max_tuning_iterations(2)
        self.t.set_max_tuning_duration(10)

        with tempfile.TemporaryDirectory() as td:
            results_file = os.path.join(td, "npu_tunable_results.csv")
            untuned_file = os.path.join(td, "npu_tunable_untuned.csv")
            self.t.set_filename(results_file, insert_device_ordinal=False)
            self.t.set_untuned_filename(untuned_file, insert_device_ordinal=False)

            x = torch.randn(32, 64, device="npu:0", dtype=torch.float16)
            w = torch.randn(48, 64, device="npu:0", dtype=torch.float16)
            a = torch.randn(8, 16, 32, device="npu:0", dtype=torch.float16)
            b = torch.randn(8, 32, 12, device="npu:0", dtype=torch.float16)

            with self.t.patch():
                _ = torch.nn.functional.linear(x, w)
                _ = torch.bmm(a, b)
                torch.npu.synchronize()

            self.assertTrue(self.t.write_untuned_file())
            self.assertTrue(self.t.write_file())
            self.assertTrue(os.path.exists(results_file))
            self.assertTrue(os.path.exists(untuned_file))

            before = len(self.t.get_results())
            self.t.clear_results()
            self.assertEqual(len(self.t.get_results()), 0)
            self.assertTrue(self.t.read_file(results_file))
            self.t.tune_gemm_in_file(untuned_file)
            after = len(self.t.get_results())
            self.assertGreaterEqual(after, before)
            self.assertGreater(after, 0)

    def test_mgpu_offline_outputs(self):
        self.t.enable(True)
        self.t.tuning_enable(False)
        self.t.record_untuned_enable(True)

        with tempfile.TemporaryDirectory() as td:
            results_base = os.path.join(td, "npu_tunable_results.csv")
            untuned_file = os.path.join(td, "npu_tunable_untuned.csv")
            self.t.set_filename(results_base, insert_device_ordinal=False)
            self.t.set_untuned_filename(untuned_file, insert_device_ordinal=False)

            x = torch.randn(16, 32, device="npu:0", dtype=torch.float16)
            y = torch.randn(32, 8, device="npu:0", dtype=torch.float16)
            with self.t.patch():
                _ = torch.mm(x, y)
                _ = torch.mm(x, y[:, :4].contiguous())
                torch.npu.synchronize()

            self.assertTrue(self.t.write_untuned_file())
            self.assertTrue(os.path.exists(untuned_file))

            stats = self.t.mgpu_tune_gemm_in_file(untuned_file, 2)
            self.assertEqual(stats["num_input_files"], 1)
            self.assertEqual(stats["num_gpus"], 2)
            self.assertGreaterEqual(stats["num_input_rows"], 2)
            self.assertGreaterEqual(stats["num_unique_rows"], 2)
            self.assertEqual(len(stats["result_files"]), 2)
            self.assertEqual(len(stats["full_result_files"]), 2)
            self.assertTrue(os.path.exists(os.path.join(td, "npu_tunable_results0.csv")))
            self.assertTrue(os.path.exists(os.path.join(td, "npu_tunable_results1.csv")))
            self.assertTrue(os.path.exists(os.path.join(td, "npu_tunable_results_full0.csv")))
            self.assertTrue(os.path.exists(os.path.join(td, "npu_tunable_results_full1.csv")))

    def test_validators_are_stable(self):
        validators1 = dict(self.t.get_validators())
        validators2 = dict(self.t.get_validators())
        self.assertEqual(validators1, validators2)
        self.assertTrue("PT_BACKEND" in validators1)
        self.assertTrue("PT_VERSION" in validators1)
        self.assertTrue("TUNABLE_FORMAT_VERSION" in validators1)

    def test_record_untuned_auto_dump(self):
        self.t.enable(True)
        self.t.tuning_enable(False)
        self.t.record_untuned_enable(True)
        with tempfile.TemporaryDirectory() as td:
            prev = os.environ.get("PYTORCH_TUNABLEOP_UNTUNED_FILENAME")
            try:
                os.environ["PYTORCH_TUNABLEOP_UNTUNED_FILENAME"] = os.path.join(td, "tunableop_untuned.csv")
                # Re-enable record mode to refresh env-driven filename.
                self.t.record_untuned_enable(True)
                x = torch.randn(8, 16, device="npu:0", dtype=torch.float16)
                w = torch.randn(12, 16, device="npu:0", dtype=torch.float16)
                with self.t.patch():
                    _ = torch.nn.functional.linear(x, w)
                    torch.npu.synchronize()
                expected = os.path.join(td, f"tunableop_untuned{torch.npu.current_device()}.csv")
                self.assertTrue(os.path.exists(expected))
            finally:
                if prev is None:
                    os.environ.pop("PYTORCH_TUNABLEOP_UNTUNED_FILENAME", None)
                else:
                    os.environ["PYTORCH_TUNABLEOP_UNTUNED_FILENAME"] = prev


if __name__ == "__main__":
    run_tests()
