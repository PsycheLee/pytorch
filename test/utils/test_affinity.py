import os
os.environ['CPU_AFFINITY_CONF'] = '1'
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.utils.affinity import _set_thread_affinity
import subprocess
import sys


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
import torch
import torch_npu
import re
import glob
def get_all_threads_affinity():
    pid = os.getpid()
    threads = {}
    
    for task_path in glob.glob(f"/proc/{pid}/task/*"):
        tid = task_path.split('/')[-1]
        if not tid.isdigit():
            continue
        tid = int(tid)
        
        try:
            # 读取线程名
            with open(f"{task_path}/comm", 'r') as f:
                thread_name = f.read().strip()
            
            # 读取 CPU affinity
            with open(f"{task_path}/status", 'r') as f:
                content = f.read()
                match = re.search(r'Cpus_allowed_list:\s*(.*)', content)
                if match:
                    cpus_str = match.group(1).strip()
                    cpus = parse_cpu_range(cpus_str)
                    threads[thread_name] = {
                        'tid': tid,
                        'cpus': cpus
                    }
        except:
            continue
    
    return threads

def parse_cpu_range(cpus_str):
    cpus = []
    for range_str in cpus_str.split(','):
        if '-' in range_str:
            start, end = map(int, range_str.split('-'))
            cpus.extend(range(start, end + 1))
        else:
            cpus.append(int(range_str))
    return sorted(cpus)

# 初始化NPU
a = torch.tensor([1], device="npu")
b = a + 1

# 获取所有线程
threads = get_all_threads_affinity()

# 查找 ACL_THREAD
acl_thread = None

for name, info in threads.items():
    if 'acl_thread' in name:
        acl_thread = info

# 输出结果
cpu_affinity = os.getenv('CPU_AFFINITY_CONF')
total_cpus = os.cpu_count()
device_count = torch_npu.npu.device_count()
block_size = total_cpus // device_count if device_count > 0 else total_cpus
actual_cores = sorted(list(os.sched_getaffinity(os.getpid())))
default_cores = sorted(list(range(0, block_size)))

print(f"DEFAULT:{','.join(map(str, default_cores))}")

if acl_thread:
    print(f"ACL_THREAD:{','.join(map(str, acl_thread['cpus']))}")
else:
    print("ACL_THREAD: 未找到")

print(f"TOTAL_CPUS:{total_cpus}")
print(f"DEVICE_COUNT:{device_count}")
print(f"CPU_AFFINITY_CONF:{cpu_affinity}")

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
            'actual_cores': set(int(x) for x in output.get('ACL_THREAD', '').split(',') if x),
            'default_cores': set(int(x) for x in output.get('DEFAULT', '').split(',') if x),
            'total_cpus': int(output.get('TOTAL_CPUS', '0')),
            'device_count': int(output.get('DEVICE_COUNT', '0')),
            'stderr': result.stderr
        }

    def test_env_var_mode_only_digit(self):
        """Test CPU_AFFINITY_CONF with mode only (digit)"""
        result = self._run_with_env('1')
        self.assertEqual(len(result['actual_cores']), len(result['default_cores']))

    def test_env_var_mode_digit_2(self):
        """Test CPU_AFFINITY_CONF with mode 2"""
        result = self._run_with_env('2')
        self.assertEqual(len(result['actual_cores']), 1)

    def test_env_var_mode_with_prefix(self):
        """Test CPU_AFFINITY_CONF with mode: prefix"""
        result = self._run_with_env('mode:1')
        self.assertEqual(result['actual_cores'], result['default_cores'])

    def test_env_var_npu_affine(self):
        """Test CPU_AFFINITY_CONF with npu_affine setting"""
        result = self._run_with_env('1,npu_affine:1')
        self.assertGreater(len(result['actual_cores']), 0)

    def test_env_var_lazy_bind(self):
        """Test CPU_AFFINITY_CONF with lazy_bind setting"""
        result = self._run_with_env('1,lazy_bind:1')
        self.assertEqual(len(result['actual_cores']), len(result['default_cores']))

    def test_env_var_force_mode(self):
        """Test CPU_AFFINITY_CONF with force setting"""
        result = self._run_with_env('1,force:1')
        self.assertEqual(len(result['actual_cores']), len(result['default_cores']))

    def test_env_var_force_disabled(self):
        """Test CPU_AFFINITY_CONF with force:0"""
        result = self._run_with_env('1,force:0')
        self.assertEqual(len(result['actual_cores']), len(result['default_cores']))

    def test_env_var_single_device_core_range(self):
        """Test CPU_AFFINITY_CONF with single device core range: npu0:0-6"""
        result = self._run_with_env('1,npu0:0-6')
        self.assertEqual(result['actual_cores'], {0,1,2,3,4,5,6})

    def test_env_var_single_device_single_core(self):
        """Test CPU_AFFINITY_CONF with single device single core: npu0:5"""
        result = self._run_with_env('1,npu0:5')
        self.assertEqual(len(result['actual_cores']), 1)

    def test_env_var_multiple_devices(self):
        """Test CPU_AFFINITY_CONF with multiple devices: npu0:0-1,npu1:2-5"""
        result = self._run_with_env('1,npu0:0-1,npu1:2-5')
        self.assertEqual(len(result['actual_cores']), 2)

    def test_env_var_multiple_devices_multiple_ranges(self):
        """Test CPU_AFFINITY_CONF with multiple devices and multiple ranges: npu0:0-1,npu1:2-5,npu0:4-9"""
        result = self._run_with_env('1,npu0:0-1,npu1:2-5,npu0:4-9')
        self.assertEqual(len(result['actual_cores']), 8)

    def test_env_var_all_options(self):
        """Test CPU_AFFINITY_CONF with all options: mode:1,npu_affine:0,lazy_bind:1,force:0,npu0:0-3,npu1:4-7,npu0:8-9"""
        result = self._run_with_env('mode:1,npu_affine:0,lazy_bind:1,force:0,npu0:0-3,npu1:4-7,npu0:8-9')
        self.assertEqual(len(result['actual_cores']), 6)


class TestAffinitySetThread(TestCase):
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
        expected_set = set(range(valid_range[0], valid_range[1] + 1))
        self.assertEqual(cpus, expected_set)

    def test_set_thread_affinity_mul_valid_range(self):
        valid_range = [[2, 5], [8, 10]]
        _set_thread_affinity(valid_range)
        cpus = os.sched_getaffinity(os.getpid())
        expected_set = set(range(valid_range[0][0], valid_range[0][1] + 1)).union(range(valid_range[1][0], valid_range[1][1] + 1))
        self.assertEqual(cpus, expected_set)

    def test_set_thread_affinity_none(self):
        _set_thread_affinity()
        expected_set = set(range(0, os.cpu_count() // torch_npu.npu.device_count()))
        cpus = os.sched_getaffinity(os.getpid())
        self.assertEqual(cpus, expected_set)


if __name__ == '__main__':
    run_tests()