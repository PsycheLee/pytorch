import os
import multiprocessing
import shutil
import torch
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests


# 设置多进程启动方式为 spawn，因为 NPU 不能在 fork 后的子进程中重新初始化
try:
    multiprocessing.set_start_method('spawn')
except RuntimeError:
    pass  # 可能已经设置过了


def extract_aclrtQueryEventStatus_count(prof_dir):
    """
    从 profiler 生成的结果中提取 aclrtQueryEventStatus 的调用次数。
    使用 Linux 系统命令（find/grep/awk）解析 api_statistic.csv 文件。
 
    Args:
        prof_dir: str，profiling 结果目录路径
        
    Returns:
        count: int，aclrtQueryEventStatus 的调用次数，未找到则返回 0
    """
    import subprocess

    count = 0

    try:
        # 使用 find 命令查找 api_statistic.csv 文件
        find_result = subprocess.run(
            ["find", prof_dir, "-name", "api_statistic.csv", "-type", "f"],
            capture_output=True, text=True, timeout=30
        )

        if find_result.returncode == 0 and find_result.stdout.strip():
            # 获取找到的第一个 csv 文件
            csv_file = find_result.stdout.strip().split('\n')[0]
            # 查找 aclrtQueryEventStatus 行，然后提取第 5 列（调用次数）
            grep_result = subprocess.run(
                ["grep", "aclrtQueryEventStatus", csv_file],
                capture_output=True, text=True, timeout=10
            )

            if grep_result.returncode == 0 and grep_result.stdout.strip():
                # 使用 awk 提取第 5 列（调用次数）
                awk_result = subprocess.run(
                    ["awk", "-F,", '{print $5}'],
                    input=grep_result.stdout,
                    capture_output=True, text=True, timeout=10
                )
                if awk_result.returncode == 0 and awk_result.stdout.strip():
                    count = int(awk_result.stdout.strip())
    except (subprocess.TimeoutExpired, subprocess.CalledProcessError, ValueError):
        pass
    return count


def run_matmul_with_profiling(result_queue, enable_lazy_reclaim):
    """
    在独立进程中运行 matmul 测试并返回 aclrtQueryEventStatus 调用次数。

    Args:
        result_queue: multiprocessing.Queue，用于返回结果
        enable_lazy_reclaim: bool，是否开启 lazy reclaim 功能
    """
    # 设置环境变量（必须在导入 torch_npu 之前设置）
    if enable_lazy_reclaim:
        os.environ["PYTORCH_NPU_ALLOC_CONF"] = "multi_stream_lazy_reclaim:True"
    else:
        # 确保环境变量不存在或为 False
        if "PYTORCH_NPU_ALLOC_CONF" in os.environ:
            del os.environ["PYTORCH_NPU_ALLOC_CONF"]

    # 重新初始化 NPU（确保环境变量生效）
    torch.npu.init()

    # 创建临时目录用于存放 profiling 结果（使用绝对路径）
    prof_dir = os.path.abspath("./prof_" + str(enable_lazy_reclaim))

    try:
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
                on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(prof_dir)) as prof:

            # 预分配张量，每个 2048x2048 float32 = 16MB
            a = torch.empty((2048, 2048), dtype=torch.float32, device="npu")
            b = torch.empty((2048, 2048), dtype=torch.float32, device="npu")
            c = torch.empty((2048, 2048), dtype=torch.float32, device="npu")
            d = torch.empty((2048, 2048), dtype=torch.float32, device="npu")
            e = torch.empty((2048, 2048), dtype=torch.float32, device="npu")
            f = torch.empty((2048, 2048), dtype=torch.float32, device="npu")

            # 在多个流上记录张量
            a.record_stream(stream0)
            a.record_stream(stream1)
            a.record_stream(stream2)

            # 在多流上执行 matmul 操作
            for _ in range(50):
                with torch.npu.stream(stream0):
                    torch.matmul(a, b, out=c)
                with torch.npu.stream(stream1):
                    torch.matmul(a, b, out=d)
                with torch.npu.stream(stream2):
                    torch.matmul(a, b, out=e)

            # 释放部分张量
            a = None
            f = None

            # 触发内存分配，可能触发 process_events
            for _ in range(10):
                tmp = torch.empty((1024, 1024), dtype=torch.float32, device="npu")  # 4M

            # 同步所有流
            torch.npu.synchronize()

            # 再次分配内存
            a1 = torch.empty((2048, 2048), dtype=torch.float32, device="npu")
            f1 = torch.empty((2048, 2048), dtype=torch.float32, device="npu")

            prof.step()

        # 从 profiling 结果中提取 aclrtQueryEventStatus 调用次数
        count = extract_aclrtQueryEventStatus_count(prof_dir)
        result_queue.put(("success", count))

    except Exception as e:
        result_queue.put(("error", str(e)))
    finally:
        # 清理临时目录
        if os.path.exists(prof_dir):
            shutil.rmtree(prof_dir)


class TestMultiStreamLazyReclaim(TestCase):
    """
    测试 multi_stream_lazy_reclaim 功能对 event 查询次数的减少效果。

    原理：
    - eager reclaim 模式：每次内存分配前都调用 process_events 查询 event 状态
    - lazy reclaim 模式：仅在以下情况查询：
      1. 没找到可用内存块（!block_found）
      2. event 队列超过阈值 kLazyQuerySize（512）
    
    测试方法：
    使用 multiprocessing 分别在两个独立进程中测试：
    - 进程1：开启 multi_stream_lazy_reclaim
    - 进程2：关闭 multi_stream_lazy_reclaim
    
    每个进程独立设置环境变量，确保配置生效。
    """

    def test_lazy_reclaim_reduces_event_queries_counts(self):
        """
        对比 eager reclaim 和 lazy reclaim 模式下 aclrtQueryEventStatus 的调用次数。

        验证目标：
        lazy reclaim 模式应该显著减少 aclrtQueryEventStatus 的调用次数。
        """
        # 使用多进程分别测试两种模式
        # 进程1：测试 eager reclaim 模式（不设置环境变量）
        eager_queue = multiprocessing.Queue()
        eager_process = multiprocessing.Process(
            target=run_matmul_with_profiling,
            args=(eager_queue, False)
        )

        # 进程2：测试 lazy reclaim 模式（设置环境变量）
        lazy_queue = multiprocessing.Queue()
        lazy_process = multiprocessing.Process(
            target=run_matmul_with_profiling,
            args=(lazy_queue, True)
        )

        # 启动进程
        eager_process.start()
        lazy_process.start()

        # 等待进程完成
        eager_process.join(timeout=300)
        lazy_process.join(timeout=300)

        # 获取结果
        eager_status, eager_result = eager_queue.get()
        lazy_status, lazy_result = lazy_queue.get()

        # 检查结果
        self.assertEqual(eager_status, "success", 
                         f"Eager reclaim process failed: {eager_result}")
        self.assertEqual(lazy_status, "success",
                         f"Lazy reclaim process failed: {lazy_result}")

        eager_counts = eager_result
        lazy_counts = lazy_result
 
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
