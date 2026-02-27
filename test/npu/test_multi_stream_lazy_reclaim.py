import os
import glob
import csv
import shutil
import time
import unittest
import torch
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.common_utils import SupportedDevices


class TestMultiStreamLazyReclaim(TestCase):
    """
    测试 multi_stream_lazy_reclaim 功能对 event 查询次数的减少效果。

    原理：
    - eager reclaim 模式：每次内存分配前都调用 process_events 查询 event 状态
    - lazy reclaim 模式：仅在以下情况查询：
      1. 没找到可用内存块（!block_found）
      2. event 队列超过阈值 kLazyQuerySize（512）
    
    测试方法：
    使用 torch_npu.profiler 采集两种模式下的 API 调用统计，直接对比 aclrtQueryEventStatus
    的调用次数，验证 lazy reclaim 是否真正减少了 event 查询。
    """

    def _matmul_case_with_profiling(self):
        """
        构造多流场景下的 matmul 计算，使用 profiler 统计 event 查询次数。
        Returns:
            count: int，aclrtQueryEventStatus 的调用次数
        """
        stream0 = torch.npu.Stream()
        stream1 = torch.npu.Stream()
        stream2 = torch.npu.Stream()

        # 配置 profiler 采集 Level2 级别数据（包含所有 API 调用）
        experimental_config = torch_npu.profiler._ExperimentalConfig(
            profiler_level=torch_npu.profiler.ProfilerLevel.Level2)

        with torch_npu.profiler.profile(
                activities=[torch_npu.profiler.ProfilerActivity.NPU,
                            torch_npu.profiler.ProfilerActivity.CPU],
                with_stack=False,      # 不采集调用栈，减少开销
                record_shapes=False,   # 不记录 shapes
                profile_memory=False,  # 不详细分析内存
                schedule=torch_npu.profiler.schedule(
                    wait=0, warmup=0, active=1, repeat=1, skip_first=0),
                experimental_config=experimental_config,
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler("./prof")) as prof:

            # 预分配张量，每个 2048x2048 float32 = 16MB
            a = torch.empty((2048, 2048), dtype=torch.float32, device="npu")
            b = torch.empty((2048, 2048), dtype=torch.float32, device="npu")
            c = torch.empty((2048, 2048), dtype=torch.float32, device="npu")
            d = torch.empty((2048, 2048), dtype=torch.float32, device="npu")
            e = torch.empty((2048, 2048), dtype=torch.float32, device="npu")
            f = torch.empty((2048, 2048), dtype=torch.float32, device="npu")

            #
            a.record_stream(stream0)
            a.record_stream(stream1)
            a.record_stream(stream2)

            # 
            for _ in range(50):
                with torch.npu.stream(stream0):
                    torch.matmul(a, b, out=c)
                with torch.npu.stream(stream1):
                    torch.matmul(a, b, out=d)
                with torch.npu.stream(stream2):
                    torch.matmul(a, b, out=e)

            # 
            a = None
            f = None

            # 
            for _ in range(10):
                tmp = torch.empty((1024, 1024), dtype=torch.float32, device="npu")  # 4M

            #
            torch.npu.synchronize()

            #
            a1 = torch.empty((2048, 2048), dtype=torch.float32, device="npu")
            f1 = torch.empty((2048, 2048), dtype=torch.float32, device="npu")

            prof.step()

        # 从 profiling 结果中提取 aclrtQueryEventStatus 调用次数
        count = self._extract_aclrtQueryEventStatus_count()
        return count

    def _extract_aclrtQueryEventStatus_count(self):
        """
        从 profiler 生成的结果中提取 aclrtQueryEventStatus 的调用次数。
 
        Returns:
            count: int，aclrtQueryEventStatus 的调用次数，未找到则返回 0
        """
        import subprocess

        count = 0

        try:
            # 使用 find 命令查找 api_statistic.csv 文件
            find_result = subprocess.run(
                ["find", "./prof", "-name", "api_statistic.csv", "-type", "f"],
                capture_output=True, text=True, timeout=30
            )

            if find_result.returncode == 0 and find_result.stdout.strip():
                #
                csv_file = find_result.stdout.strip().split('\n')[0]
                # 查找 aclrtQueryEventStatus 行，然后提取第 5 列（调用次数）
                grep_result = subprocess.run(
                    ["grep", "aclrtQueryEventStatus", csv_file],
                    capture_output=True, text=True, timeout=10
                )

                if grep_result.returncode == 0 and grep_result.stdout.strip():
                    # 提取第 5 列
                    awk_result = subprocess.run(
                        ["awk", "-F,", '{print $5}'],
                        input=grep_result.stdout,
                        capture_output=True, text=True, timeout=10
                    )
                    if awk_result.returncode == 0 and awk_result.stdout.strip():
                        count = int(awk_result.stdout.strip())
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError, ValueError):
            pass

        # 清理 prof 目录，避免累积
        if os.path.exists("./prof"):
            shutil.rmtree("./prof")

        return count

    @SupportedDevices(['Ascend910A', 'Ascend910B'])
    def test_lazy_reclaim_reduces_event_queries_counts(self):
        """
        对比 eager reclaim 和 lazy reclaim 模式下 aclrtQueryEventStatus 的调用次数。

        验证目标：
        lazy reclaim 模式应该显著减少 aclrtQueryEventStatus 的调用次数，
        """
        # 清除环境变量，使用 _set_allocator_settings 控制配置
        if "PYTORCH_NPU_ALLOC_CONF" in os.environ:
            del os.environ["PYTORCH_NPU_ALLOC_CONF"]
        
        # ========== Eager reclaim 模式测试 ==========
        torch_npu.npu.memory._set_allocator_settings("multi_stream_lazy_reclaim:False")
        torch_npu.npu.empty_cache()
        torch_npu.npu.synchronize()
        
        eager_counts = self._matmul_case_with_profiling()
        
        # ========== Lazy reclaim 模式测试 ==========
        torch_npu.npu.memory._set_allocator_settings("multi_stream_lazy_reclaim:True")
        torch_npu.npu.empty_cache()
        torch_npu.npu.synchronize()
        
        lazy_counts = self._matmul_case_with_profiling()
        
        # 清理设置，恢复默认
        torch_npu.npu.memory._set_allocator_settings("multi_stream_lazy_reclaim:False")
        
        # 输出对比结果
        print(f"\n========== Event Query Count Comparison ==========")
        print(f"Eager reclaim (multi_stream_lazy_reclaim:False): {eager_counts}")
        print(f"Lazy reclaim (multi_stream_lazy_reclaim:True):  {lazy_counts}")

        # 核心验证：lazy 模式的 aclrtQueryEventStatus 调用次数必须少于 eager 模式
        # 这是验证 multi_stream_lazy_reclaim 功能生效的直接证据
        self.assertLess(
            lazy_counts, 
            eager_counts, 
            f"Lazy reclaim mode should reduce event queries. "
            f"Eager: {eager_counts}, Lazy: {lazy_counts}. "
            f"If lazy >= eager, the optimization may not be working."
        )

if __name__ == '__main__':
    run_tests()
