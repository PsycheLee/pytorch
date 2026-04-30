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
        self._prev_auto_patch = self.t.is_auto_patch_on_enable()
        self.t.enable(False)
        self.t.unpatch_torch_ops()
        self.t.clear_results()
        self.t.clear_untuned()

    def tearDown(self):
        self.t.enable(False)
        self.t.unpatch_torch_ops()
        self.t.set_auto_patch_on_enable(self._prev_auto_patch)
        self.t.clear_results()
        self.t.clear_untuned()

    def test_control_plane_and_patch_context(self):
        self.t.set_auto_patch_on_enable(False)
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

    def test_auto_patch_on_enable_switch(self):
        x = torch.randn(8, 16, device="npu:0", dtype=torch.float16)
        y = torch.randn(16, 4, device="npu:0", dtype=torch.float16)

        self.t.set_auto_patch_on_enable(False)
        self.t.enable(True)
        _ = torch.mm(x, y)
        torch.npu.synchronize()
        no_patch_results = len(self.t.get_results())

        self.t.enable(False)
        self.t.clear_results()
        self.t.set_auto_patch_on_enable(True)
        self.t.enable(True)
        _ = torch.mm(x, y)
        torch.npu.synchronize()
        auto_patch_results = len(self.t.get_results())
        self.assertEqual(no_patch_results, 0)
        self.assertGreaterEqual(auto_patch_results, 1)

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
            load = self.t.read_file(results_file)
            self.assertTrue(load["ok"])
            self.assertGreater(load["rows_loaded"], 0)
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
        self.assertTrue("TORCH_NPU_VERSION" in validators1)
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

    def test_mgpu_multi_file_aggregate_stats(self):
        self.t.enable(True)
        self.t.tuning_enable(False)
        self.t.record_untuned_enable(True)
        with tempfile.TemporaryDirectory() as td:
            f1 = os.path.join(td, "untuned_a.csv")
            f2 = os.path.join(td, "untuned_b.csv")
            with open(f1, "w", encoding="utf-8") as fp:
                fp.write("GemmTunableOp,k1\n")
                fp.write("GemmTunableOp,k2\n")
            with open(f2, "w", encoding="utf-8") as fp:
                fp.write("GemmTunableOp,k2\n")
                fp.write("GemmAndBiasTunableOp,k3\n")
            self.t.set_filename(os.path.join(td, "npu_tunable_results.csv"), insert_device_ordinal=False)
            stats = self.t.mgpu_tune_gemm_in_file(os.path.join(td, "untuned_*.csv"), 2)
            self.assertEqual(stats["num_input_files"], 2)
            self.assertEqual(stats["num_input_rows"], 4)
            self.assertEqual(stats["num_unique_rows"], 3)

    def test_read_file_dedup_stats(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "npu_tunable_results.csv")
            with open(path, "w", encoding="utf-8", newline="") as f:
                f.write("Validator,PT_BACKEND,NPU_DEMO\n")
                f.write("GemmTunableOp,key_a,ND_ON,0.123\n")
                f.write("GemmTunableOp,key_a,ND_OFF,0.456\n")  # duplicate key
                f.write("GemmAndBiasTunableOp,key_b,Default,0.789\n")
                f.write("bad_row\n")  # malformed row

            self.t.clear_results()
            stats = self.t.read_file(path)
            self.assertTrue(stats["ok"])
            self.assertEqual(stats["rows_loaded"], 2)
            self.assertGreaterEqual(stats["rows_skipped"], 2)
            self.assertEqual(len(self.t.get_results()), 2)


if __name__ == "__main__":
    run_tests()
