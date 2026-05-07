# Owner(s): ["module: tests"]
import os


os.environ["CPU_AFFINITY_CONF"] = "1"

import torch_npu
from torch_npu.testing.testcase import run_tests, TestCase
from torch_npu.utils.affinity import _reset_thread_affinity, _set_thread_affinity


class TestAffinitySetThread(TestCase):
    def test_set_thread_affinity_invalid_length(self):
        _reset_thread_affinity()
        with self.assertRaises(ValueError) as context:
            _set_thread_affinity([1, 2, 3])
        self.assertIn("Invalid core range", str(context.exception))

    def test_set_thread_affinity_negative_values(self):
        _reset_thread_affinity()
        with self.assertRaises(ValueError) as context:
            _set_thread_affinity([-1, 5])
        self.assertIn("Invalid core range", str(context.exception))

    def test_set_thread_affinity_valid_range(self):
        _reset_thread_affinity()
        valid_range = [2, 10]
        _set_thread_affinity(valid_range)
        cpus = os.sched_getaffinity(os.getpid())
        expected_set = set(range(valid_range[0], valid_range[1] + 1))
        self.assertEqual(cpus, expected_set)

    def test_set_thread_affinity_mul_valid_range(self):
        _reset_thread_affinity()
        valid_range = [[2, 5], [8, 10]]
        _set_thread_affinity(valid_range)
        cpus = os.sched_getaffinity(os.getpid())
        expected_set = set(range(valid_range[0][0], valid_range[0][1] + 1)).union(
            range(valid_range[1][0], valid_range[1][1] + 1)
        )
        self.assertEqual(cpus, expected_set)

    def test_set_thread_affinity_none(self):
        _reset_thread_affinity()
        _set_thread_affinity()
        expected_set = set(range(os.cpu_count() // torch_npu.npu.device_count()))
        cpus = os.sched_getaffinity(os.getpid())
        self.assertEqual(cpus, expected_set)


if __name__ == "__main__":
    run_tests()
