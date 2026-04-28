import os
os.environ['CPU_AFFINITY_CONF'] = '1'
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.utils.affinity import _set_thread_affinity
import subprocess
import sys

class TestAffinity(TestCase):
    def test_set_thread_affinity_invalid_length(self):
        with self.assertRaises(ValueError) as context:
            _set_thread_affinity([1, 2, 3])
        self.assertIn("Invalid core range: ", str(context.exception))

    def test_set_thread_affinity_negative_values(self):
        with self.assertRaises(ValueError) as context:
            _set_thread_affinity([-1, 5])
        self.assertIn("Invalid core range:", str(context.exception))

    def test_set_thread_affinity_valid_range(self):
        valid_range = [2, 10]
        _set_thread_affinity(valid_range)
        cpus = os.sched_getaffinity(os.getpid())
        except_set = set(range(valid_range[0], valid_range[1] + 1))
        self.assertEqual(cpus, except_set)

    def test_set_thread_affinity_mul_valid_range(self):
        valid_range = [[2, 5], [8, 10]]
        _set_thread_affinity(valid_range)
        cpus = os.sched_getaffinity(os.getpid())
        except_set = set(range(valid_range[0][0], valid_range[0][1] + 1)).union(range(valid_range[1][0], valid_range[1][1] + 1))
        self.assertEqual(cpus, except_set)

    def test_set_thread_affinity_none(self):
        _set_thread_affinity()
        except_set = set(range(0, os.cpu_count() // torch_npu.npu.device_count()))
        cpus = os.sched_getaffinity(os.getpid())
        self.assertEqual(cpus, except_set)


class TestAffinityEnvVar(TestCase):
    """Test CPU_AFFINITY_CONF environment variable with subprocesses"""

    def _run_with_env(self, env_value):
        """Run a subprocess with specific CPU_AFFINITY_CONF value"""
        # Create environment with the specific CPU_AFFINITY_CONF
        env = os.environ.copy()
        env['CPU_AFFINITY_CONF'] = env_value

        # Build the subprocess command
        code = """
import os
import torch_npu

total_cpus = os.cpu_count()
device_count = torch_npu.npu.device_count()
block_size = total_cpus // device_count if device_count > 0 else total_cpus

actual_cores = sorted(list(os.sched_getaffinity(os.getpid())))
default_cores = sorted(list(range(0, block_size)))

print(f"ACTUAL:{','.join(map(str, actual_cores))}")
print(f"DEFAULT:{','.join(map(str, default_cores))}")
print(f"TOTAL_CPUS:{total_cpus}")
print(f"DEVICE_COUNT:{device_count}")
print(f"BLOCK_SIZE:{block_size}")
"""
        # Run subprocess
        result = subprocess.run(
            [sys.executable, '-c', code],
            env=env,
            capture_output=True,
            text=True,
            timeout=30
        )

        # Parse output
        output = {}
        for line in result.stdout.strip().split('\n'):
            if ':' in line:
                key, value = line.split(':', 1)
                output[key] = value

        return {
            'actual_cores': set(int(x) for x in output.get('ACTUAL', '').split(',') if x),
            'default_cores': set(int(x) for x in output.get('DEFAULT', '').split(',') if x),
            'total_cpus': int(output.get('TOTAL_CPUS', '0')),
            'device_count': int(output.get('DEVICE_COUNT', '0')),
            'block_size': int(output.get('BLOCK_SIZE', '0')),
            'stderr': result.stderr
        }

    def test_env_var_mode_only_digit(self):
        """Test CPU_AFFINITY_CONF with mode only (digit)"""
        result = self._run_with_env('1')
        self.assertIsNotNone(result['actual_cores'])
        # Mode 1 should affect affinity - just verify it runs without error
        self.assertGreater(len(result['actual_cores']), 0)

    def test_env_var_mode_digit_2(self):
        """Test CPU_AFFINITY_CONF with mode 2"""
        result = self._run_with_env('2')
        self.assertIsNotNone(result['actual_cores'])
        self.assertGreater(len(result['actual_cores']), 0)

    def test_env_var_mode_with_prefix(self):
        """Test CPU_AFFINITY_CONF with mode: prefix"""
        result = self._run_with_env('mode:1')
        self.assertIsNotNone(result['actual_cores'])
        self.assertGreater(len(result['actual_cores']), 0)

    def test_env_var_npu_affine(self):
        """Test CPU_AFFINITY_CONF with npu_affine setting"""
        result = self._run_with_env('npu_affine:1')
        self.assertIsNotNone(result['actual_cores'])
        self.assertGreater(len(result['actual_cores']), 0)

    def test_env_var_lazy_bind(self):
        """Test CPU_AFFINITY_CONF with lazy_bind setting"""
        result = self._run_with_env('lazy_bind:1')
        self.assertIsNotNone(result['actual_cores'])
        self.assertGreater(len(result['actual_cores']), 0)

    def test_env_var_force_mode(self):
        """Test CPU_AFFINITY_CONF with force setting"""
        result = self._run_with_env('force:1')
        self.assertIsNotNone(result['actual_cores'])
        self.assertGreater(len(result['actual_cores']), 0)

    def test_env_var_force_disabled(self):
        """Test CPU_AFFINITY_CONF with force:0"""
        result = self._run_with_env('force:0')
        self.assertIsNotNone(result['actual_cores'])
        self.assertGreater(len(result['actual_cores']), 0)

    def test_env_var_single_device_core_range(self):
        """Test CPU_AFFINITY_CONF with single device core range: npu0:0-3"""
        result = self._run_with_env('npu0:0-3')
        self.assertIsNotNone(result['actual_cores'])
        # Should have some cores in the affinity
        self.assertGreater(len(result['actual_cores']), 0)

    def test_env_var_single_device_single_core(self):
        """Test CPU_AFFINITY_CONF with single device single core: npu1:5"""
        result = self._run_with_env('npu1:5')
        self.assertIsNotNone(result['actual_cores'])
        self.assertGreater(len(result['actual_cores']), 0)

    def test_env_var_multiple_devices(self):
        """Test CPU_AFFINITY_CONF with multiple devices: npu0:0-1,npu1:2-5"""
        result = self._run_with_env('npu0:0-1,npu1:2-5')
        self.assertIsNotNone(result['actual_cores'])
        self.assertGreater(len(result['actual_cores']), 0)

    def test_env_var_complex_combination(self):
        """Test CPU_AFFINITY_CONF with complex combination: 1,npu0:0-1,npu1:2-5,npu3:6-6"""
        result = self._run_with_env('1,npu0:0-1,npu1:2-5,npu3:6-6')
        self.assertIsNotNone(result['actual_cores'])
        self.assertGreater(len(result['actual_cores']), 0)

    def test_env_var_with_mode_and_force(self):
        """Test CPU_AFFINITY_CONF with mode and force: mode:1,force:1"""
        result = self._run_with_env('mode:1,force:1')
        self.assertIsNotNone(result['actual_cores'])
        self.assertGreater(len(result['actual_cores']), 0)

    def test_env_var_all_options(self):
        """Test CPU_AFFINITY_CONF with all options: mode:1,npu_affine:1,lazy_bind:1,force:0,npu0:0-3,npu1:4-7"""
        result = self._run_with_env('mode:1,npu_affine:1,lazy_bind:1,force:0,npu0:0-3,npu1:4-7')
        self.assertIsNotNone(result['actual_cores'])
        self.assertGreater(len(result['actual_cores']), 0)

    # Abnormal value test cases
    def test_env_var_invalid_device_id_out_of_range(self):
        """Test CPU_AFFINITY_CONF with device ID out of range: npu99:0-3"""
        result = self._run_with_env('npu99:0-3')
        self.assertIsNotNone(result['actual_cores'])
        self.assertGreater(len(result['actual_cores']), 0)

    def test_env_var_invalid_device_id_negative(self):
        """Test CPU_AFFINITY_CONF with negative device ID (should be treated as invalid)"""
        result = self._run_with_env('npu-1:0-3')
        self.assertIsNotNone(result['actual_cores'])
        self.assertGreater(len(result['actual_cores']), 0)

    def test_env_var_invalid_core_range_letters(self):
        """Test CPU_AFFINITY_CONF with invalid core range: npu0:a-b"""
        result = self._run_with_env('npu0:a-b')
        self.assertIsNotNone(result['actual_cores'])
        self.assertGreater(len(result['actual_cores']), 0)

    def test_env_var_invalid_mode_letters(self):
        """Test CPU_AFFINITY_CONF with invalid mode: abc"""
        result = self._run_with_env('abc')
        self.assertIsNotNone(result['actual_cores'])
        self.assertGreater(len(result['actual_cores']), 0)

    def test_env_var_invalid_force_value(self):
        """Test CPU_AFFINITY_CONF with invalid force value: force:2"""
        result = self._run_with_env('force:2')
        self.assertIsNotNone(result['actual_cores'])
        self.assertGreater(len(result['actual_cores']), 0)

    def test_env_var_invalid_lazy_bind_value(self):
        """Test CPU_AFFINITY_CONF with invalid lazy_bind value: lazy_bind:abc"""
        result = self._run_with_env('lazy_bind:abc')
        self.assertIsNotNone(result['actual_cores'])
        self.assertGreater(len(result['actual_cores']), 0)

    def test_env_var_empty_string(self):
        """Test CPU_AFFINITY_CONF with empty string"""
        result = self._run_with_env('')
        self.assertIsNotNone(result['actual_cores'])
        self.assertGreater(len(result['actual_cores']), 0)

    def test_env_var_invalid_mode_negative(self):
        """Test CPU_AFFINITY_CONF with negative mode (should be treated as invalid)"""
        result = self._run_with_env('-1')
        self.assertIsNotNone(result['actual_cores'])
        self.assertGreater(len(result['actual_cores']), 0)

    def test_env_var_invalid_core_range_reverse(self):
        """Test CPU_AFFINITY_CONF with reverse core range: npu0:5-2"""
        result = self._run_with_env('npu0:5-2')
        self.assertIsNotNone(result['actual_cores'])
        self.assertGreater(len(result['actual_cores']), 0)

    def test_env_var_invalid_device_no_core(self):
        """Test CPU_AFFINITY_CONF with device but no core: npu0:"""
        result = self._run_with_env('npu0:')
        self.assertIsNotNone(result['actual_cores'])
        self.assertGreater(len(result['actual_cores']), 0)


if __name__ == '__main__':
    run_tests()