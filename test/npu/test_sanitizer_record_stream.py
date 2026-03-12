# Owner(s): ["module: npu"]
"""
端到端系统测试：NPU Sanitizer record_stream 检测功能

record_stream 的正确理解（根据 PyTorch 文档）：

record_stream 的目的是保证内存生命周期安全。当张量在一个流上分配，
在另一个流上使用时：

判断是否需要 record_stream：
- 如果创建流等待了使用流（wait_stream/wait_event/synchronize）→ 不需要 record_stream
- 其他情况 → 需要 record_stream

核心区别：
- 创建流等待使用流：用户手动控制内存复用，安全
- 使用流等待创建流：只解决数据竞争，不能替代 record_stream

注意：torch_npu.npu.synchronize() 会让所有流等待所有其他流，
包括创建流等待使用流，所以不需要 record_stream。

测试场景矩阵：
┌──────────────────────────────────────┬──────────────────┬──────────────────┐
│                                      │ 无 record_stream │ 有 record_stream │
├──────────────────────────────────────┼──────────────────┼──────────────────┤
│ 无同步                               │ 数据竞争 + 缺失    │ 数据竞争           │
│                                      │ record_stream ✓  │                  │
├──────────────────────────────────────┼──────────────────┼──────────────────┤
│ 使用流等待创建流                      │ 缺失             │ 正常 ✓           │
│ (wait_event/wait_stream)             │ record_stream ✓  │                  │
│ 只解决数据竞争，不能替代 record_stream │                  │                  │
├──────────────────────────────────────┼──────────────────┼──────────────────┤
│ 创建流等待使用流                      │ 正常 ✓           │ 正常 ✓           │
│ (wait_stream/wait_event/synchronize) │ 不需要record_stream│                  │
│ 用户手动控制内存复用，安全             │                  │                  │
└──────────────────────────────────────┴──────────────────┴──────────────────┘
"""

import os
import io
import contextlib

import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests


def setup_sanitizer():
    """设置 sanitizer 环境变量并启用 sanitizer"""
    os.environ['TORCH_NPU_SANITIZER'] = '1'
    os.environ['TORCH_NPU_SANITIZER_CHECK_RECORD_STREAM'] = '1'
    
    # 直接启用 sanitizer
    import torch_npu.npu._sanitizer as sanitizer
    sanitizer.npu_sanitizer.check_record_stream = True
    if not sanitizer.npu_sanitizer.enabled:
        sanitizer.npu_sanitizer.enable()


def reset_sanitizer():
    """重置 sanitizer 状态"""
    import torch_npu.npu._sanitizer as sanitizer
    # 退出 dispatch mode
    if sanitizer.npu_sanitizer.dispatch is not None:
        try:
            sanitizer.npu_sanitizer.dispatch.__exit__(None, None, None)
        except Exception:
            pass
        sanitizer.npu_sanitizer.dispatch = None
    sanitizer.npu_sanitizer.event_handler = None
    sanitizer.npu_sanitizer.enabled = False


class TestMissingSynchronization(TestCase):
    """
    场景：缺少同步（数据竞争）
    
    张量在一个流上创建/写入，在另一个流上读取/写入，
    没有进行同步操作，导致数据竞争。
    """

    def setUp(self):
        """每个测试前重置并启用 sanitizer"""
        reset_sanitizer()
        setup_sanitizer()

    def tearDown(self):
        """每个测试后重置 sanitizer"""
        reset_sanitizer()

    def test_write_read_race(self):
        """
        场景：写-读数据竞争
        
        默认流写入 → stream1 读取（无同步）
        """
        # 默认流创建张量（写入）
        x = torch.randn(100, device='npu')
        
        stream1 = torch_npu.npu.Stream()
        
        stderr_capture = io.StringIO()
        error_detected = False
        
        with contextlib.redirect_stderr(stderr_capture):
            try:
                # stream1 读取（无同步）→ 数据竞争
                with torch_npu.npu.stream(stream1):
                    y = x + 1
                torch_npu.npu.synchronize()
            except Exception as e:
                error_detected = True
        
        stderr_output = stderr_capture.getvalue()
        
        # 应该检测到数据竞争或 record_stream 问题
        self.assertTrue(
            error_detected or "race" in stderr_output.lower() 
            or "unsynchronized" in stderr_output.lower()
            or "record_stream" in stderr_output.lower(),
            f"应该检测到数据竞争。stderr: {stderr_output}"
        )

    def test_write_write_race(self):
        """
        场景：写-写数据竞争
        
        stream1 写入 → stream2 写入（无同步）
        """
        
        x = torch.randn(100, device='npu')
        
        stream1 = torch_npu.npu.Stream()
        stream2 = torch_npu.npu.Stream()
        
        stderr_capture = io.StringIO()
        error_detected = False
        
        with contextlib.redirect_stderr(stderr_capture):
            try:
                with torch_npu.npu.stream(stream1):
                    x.add_(1)
                
                # stream2 写入（无同步）→ 数据竞争
                with torch_npu.npu.stream(stream2):
                    x.mul_(2)
                
                torch_npu.npu.synchronize()
            except Exception as e:
                error_detected = True
        
        stderr_output = stderr_capture.getvalue()
        
        self.assertTrue(
            error_detected or "race" in stderr_output.lower() 
            or "unsynchronized" in stderr_output.lower(),
            f"应该检测到写-写数据竞争。stderr: {stderr_output}"
        )

    def test_read_write_race(self):
        """
        场景：读-写数据竞争
        
        stream1 读取 → stream2 写入（无同步）
        """
        
        x = torch.randn(100, device='npu')
        
        stream1 = torch_npu.npu.Stream()
        stream2 = torch_npu.npu.Stream()
        
        stderr_capture = io.StringIO()
        error_detected = False
        
        with contextlib.redirect_stderr(stderr_capture):
            try:
                with torch_npu.npu.stream(stream1):
                    y = x + 1
                
                # stream2 写入（无同步）→ 数据竞争
                with torch_npu.npu.stream(stream2):
                    x.copy_(torch.zeros_like(x))
                
                torch_npu.npu.synchronize()
            except Exception as e:
                error_detected = True
        
        stderr_output = stderr_capture.getvalue()
        
        self.assertTrue(
            error_detected or "race" in stderr_output.lower() 
            or "unsynchronized" in stderr_output.lower(),
            f"应该检测到读-写数据竞争。stderr: {stderr_output}"
        )

    def test_has_record_stream_but_no_sync(self):
        """
        场景：有 record_stream 但无同步 → 仍有数据竞争
        """
        
        x = torch.randn(100, device='npu')
        
        stream1 = torch_npu.npu.Stream()
        
        # 调用 record_stream（解决内存复用问题）
        x.record_stream(stream1)
        
        stderr_capture = io.StringIO()
        error_detected = False
        
        with contextlib.redirect_stderr(stderr_capture):
            try:
                # 但没有同步，仍然有数据竞争
                with torch_npu.npu.stream(stream1):
                    y = x + 1
                torch_npu.npu.synchronize()
            except Exception as e:
                error_detected = True
        
        stderr_output = stderr_capture.getvalue()
        
        # 应该检测到数据竞争（record_stream 不能解决同步问题）
        self.assertTrue(
            error_detected or "race" in stderr_output.lower() 
            or "unsynchronized" in stderr_output.lower(),
            f"record_stream 不能解决同步问题，应该检测到数据竞争。stderr: {stderr_output}"
        )


class TestMissingRecordStream(TestCase):
    """
    场景：缺少 record_stream
    
    record_stream 的正确理解：
    
    record_stream 的目的是保证内存生命周期安全。当张量在一个流上分配，
    在另一个流上使用时：
    
    - 如果在使用流使用完成后，创建流等待了使用流 → 不需要 record_stream
      （用户手动保证了内存复用安全）
    
    - 如果在使用流使用完成后，创建流没有等待使用流 → 需要 record_stream
      （需要框架保证内存复用安全）
    
    注意：使用流等待创建流只是解决了数据竞争，不能替代 record_stream！
    因为这只保证了使用流在创建流之后执行，但没有保证创建流会等待使用流完成。
    """

    def setUp(self):
        """每个测试前重置并启用 sanitizer"""
        reset_sanitizer()
        setup_sanitizer()

    def tearDown(self):
        """每个测试后重置 sanitizer"""
        reset_sanitizer()

    def test_sync_but_no_record_stream(self):
        """
        场景：有设备同步但无 record_stream
        
        默认流创建 → stream1 使用 → 设备同步（无 record_stream）
        
        注意：torch_npu.npu.synchronize() 会让所有流等待所有其他流，
        包括创建流等待使用流，所以不需要 record_stream。
        
        这个测试用例验证：设备同步后，不需要 record_stream。
        """
        
        # 默认流创建张量
        x = torch.randn(100, device='npu')
        
        stream1 = torch_npu.npu.Stream()
        
        stderr_capture = io.StringIO()
        error_raised = False
        
        with contextlib.redirect_stderr(stderr_capture):
            try:
                # 在 stream1 使用（无 record_stream）
                with torch_npu.npu.stream(stream1):
                    y = x + 1
                
                # 设备同步：让所有流等待所有其他流
                # 包括创建流（默认流）等待使用流（stream1）
                torch_npu.npu.synchronize()
            except Exception as e:
                error_raised = True
        
        stderr_output = stderr_capture.getvalue()
        
        # 设备同步后，创建流等待了使用流，不需要 record_stream
        self.assertFalse(error_raised, 
            f"设备同步后不需要 record_stream。stderr: {stderr_output}")

    def test_event_sync_but_no_record_stream(self):
        """
        场景：使用流等待创建流（event 同步），但无 record_stream
        
        默认流创建 → stream1 等待默认流 → stream1 使用（无 record_stream）
        
        注意：stream1.wait_event(event) 是使用流等待创建流，
        只解决数据竞争，不能替代 record_stream。
        
        但是，最后的 torch_npu.npu.synchronize() 会让所有流等待所有其他流，
        包括创建流等待使用流，所以不需要 record_stream。
        
        这个测试用例验证：设备同步后，不需要 record_stream。
        """
        
        x = torch.randn(100, device='npu')
        
        stream1 = torch_npu.npu.Stream()
        
        # 在默认流上记录 event
        event = torch_npu.npu.Event()
        event.record()
        
        stderr_capture = io.StringIO()
        error_raised = False
        
        with contextlib.redirect_stderr(stderr_capture):
            try:
                with torch_npu.npu.stream(stream1):
                    # 使用流等待创建流（只解决数据竞争）
                    stream1.wait_event(event)
                    # 无 record_stream
                    y = x + 1
                
                # 设备同步：让所有流等待所有其他流
                torch_npu.npu.synchronize()
            except Exception as e:
                error_raised = True
        
        stderr_output = stderr_capture.getvalue()
        
        # 设备同步后，创建流等待了使用流，不需要 record_stream
        self.assertFalse(error_raised, 
            f"设备同步后不需要 record_stream。stderr: {stderr_output}")

    def test_matmul_with_event_sync_no_record_stream(self):
        """
        场景：matmul 操作，有 event 同步但无 record_stream
        
        注意：最后的 torch_npu.npu.synchronize() 会让所有流等待所有其他流，
        包括创建流等待使用流，所以不需要 record_stream。
        """
        
        stream0 = torch_npu.npu.Stream()
        
        a = torch.empty((128, 128), device="npu")
        b = torch.empty((128, 128), device="npu")
        c = torch.empty((128, 128), device="npu")
        
        init_event = torch_npu.npu.Event()
        init_event.record()
        
        stderr_capture = io.StringIO()
        error_raised = False
        
        with contextlib.redirect_stderr(stderr_capture):
            try:
                with torch_npu.npu.stream(stream0):
                    init_event.wait()
                    torch.matmul(a, b, out=c)
                
                # 设备同步：让所有流等待所有其他流
                torch_npu.npu.synchronize()
            except Exception as e:
                error_raised = True
        
        stderr_output = stderr_capture.getvalue()
        
        # 设备同步后，创建流等待了使用流，不需要 record_stream
        self.assertFalse(error_raised, 
            f"设备同步后不需要 record_stream。stderr: {stderr_output}")

    def test_matmul_without_event_sync(self):
        """
        场景：matmul 操作，缺少 event 同步
        """
        
        stream0 = torch_npu.npu.Stream()
        
        a = torch.empty((128, 128), device="npu")
        b = torch.empty((128, 128), device="npu")
        c = torch.empty((128, 128), device="npu")
        
        # 不创建 event，不同步
        
        stderr_capture = io.StringIO()
        error_detected = False
        
        with contextlib.redirect_stderr(stderr_capture):
            try:
                with torch_npu.npu.stream(stream0):
                    # 没有 wait_event，直接使用
                    torch.matmul(a, b, out=c)
                torch_npu.npu.synchronize()
            except Exception as e:
                error_detected = True
        
        stderr_output = stderr_capture.getvalue()
        
        # 应该检测到数据竞争或 record_stream 问题
        self.assertTrue(
            error_detected or "race" in stderr_output.lower() 
            or "unsynchronized" in stderr_output.lower()
            or "record_stream" in stderr_output.lower(),
            f"应该检测到数据竞争或缺少 record_stream。stderr: {stderr_output}"
        )

    def test_multiple_streams_no_record_stream(self):
        """
        场景：张量在多个流上使用，都缺少 record_stream
        
        注意：每次 torch_npu.npu.synchronize() 都会让所有流等待所有其他流，
        包括创建流等待使用流，所以不需要 record_stream。
        """
        
        x = torch.randn(100, device='npu')
        
        stream1 = torch_npu.npu.Stream()
        stream2 = torch_npu.npu.Stream()
        stream3 = torch_npu.npu.Stream()
        
        stderr_capture = io.StringIO()
        error_raised = False
        
        with contextlib.redirect_stderr(stderr_capture):
            try:
                with torch_npu.npu.stream(stream1):
                    y1 = x + 1
                
                # 设备同步：让所有流等待所有其他流
                torch_npu.npu.synchronize()
                
                with torch_npu.npu.stream(stream2):
                    y2 = x + 2
                
                # 设备同步：让所有流等待所有其他流
                torch_npu.npu.synchronize()
                
                with torch_npu.npu.stream(stream3):
                    y3 = x + 3
                
                # 设备同步：让所有流等待所有其他流
                torch_npu.npu.synchronize()
            except Exception as e:
                error_raised = True
        
        stderr_output = stderr_capture.getvalue()
        
        # 每次设备同步后，创建流等待了使用流，不需要 record_stream
        self.assertFalse(error_raised, 
            f"设备同步后不需要 record_stream。stderr: {stderr_output}")

    def test_usage_stream_waits_creation_stream_no_record_stream(self):
        """
        场景：使用流等待创建流（解决数据竞争），但没有 record_stream
        
        关键理解：
        - stream1.wait_stream(default_stream)：使用流等待创建流
        - 这只解决了数据竞争问题
        - 但没有解决内存复用问题
        - 应该检测到缺失 record_stream
        
        时间线：
        1. x = torch.randn(...)           # 默认流创建
        2. stream1.wait_stream(default)   # 使用流等待创建流（解决数据竞争）
        3. y = x + 1                       # stream1 使用 x
        4. 没有调用 default_stream.wait_stream(stream1)
        5. 没有调用 torch_npu.npu.synchronize()
        """
        
        x = torch.randn(100, device='npu')  # 默认流创建
        
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()
        
        stderr_capture = io.StringIO()
        error_detected = False
        
        with contextlib.redirect_stderr(stderr_capture):
            try:
                # 使用流等待创建流（解决数据竞争）
                stream1.wait_stream(default_stream)
                
                # 在 stream1 使用（无 record_stream）
                with torch_npu.npu.stream(stream1):
                    y = x + 1
                
                # 关键：创建流（默认流）没有等待使用流（stream1）
                # 这里故意不调用 default_stream.wait_stream(stream1)
                # 也不调用 torch_npu.npu.synchronize()
            except Exception as e:
                error_detected = True
        
        stderr_output = stderr_capture.getvalue()
        
        # 应该检测到缺失 record_stream
        self.assertTrue(
            error_detected or "record_stream" in stderr_output.lower()
            or "missing" in stderr_output.lower(),
            f"应该检测到缺失 record_stream（使用流等待创建流不能替代 record_stream）。stderr: {stderr_output}"
        )


class TestBothMissing(TestCase):
    """
    场景：同时缺少同步和 record_stream
    """

    def setUp(self):
        """每个测试前重置并启用 sanitizer"""
        reset_sanitizer()
        setup_sanitizer()

    def tearDown(self):
        """每个测试后重置 sanitizer"""
        reset_sanitizer()

    def test_no_sync_no_record_stream(self):
        """
        场景：无同步 + 无 record_stream
        
        默认流创建 → stream1 使用（无同步，无 record_stream）
        """
        
        x = torch.randn(100, device='npu')
        
        stream1 = torch_npu.npu.Stream()
        
        stderr_capture = io.StringIO()
        error_detected = False
        
        with contextlib.redirect_stderr(stderr_capture):
            try:
                # 无同步，无 record_stream
                with torch_npu.npu.stream(stream1):
                    y = x + 1
                torch_npu.npu.synchronize()
            except Exception as e:
                error_detected = True
        
        stderr_output = stderr_capture.getvalue()
        
        # 应该检测到问题（数据竞争或 record_stream 缺失）
        self.assertTrue(
            error_detected or "race" in stderr_output.lower() 
            or "record_stream" in stderr_output.lower()
            or "unsynchronized" in stderr_output.lower(),
            f"应该检测到数据竞争或缺少 record_stream。stderr: {stderr_output}"
        )

    def test_complex_scenario_no_sync_no_record_stream(self):
        """
        场景：复杂场景 - 多张量多流，无同步无 record_stream
        """
        
        a = torch.randn(50, device='npu')
        b = torch.randn(50, device='npu')
        c = torch.randn(50, device='npu')
        
        stream1 = torch_npu.npu.Stream()
        stream2 = torch_npu.npu.Stream()
        
        stderr_capture = io.StringIO()
        error_detected = False
        
        with contextlib.redirect_stderr(stderr_capture):
            try:
                # 无同步，无 record_stream
                with torch_npu.npu.stream(stream1):
                    x = a + b  # a, b 跨流使用
                
                with torch_npu.npu.stream(stream2):
                    y = b + c  # b, c 跨流使用，b 已在两个流上
                
                torch_npu.npu.synchronize()
            except Exception as e:
                error_detected = True
        
        stderr_output = stderr_capture.getvalue()
        
        self.assertTrue(
            error_detected or "race" in stderr_output.lower() 
            or "record_stream" in stderr_output.lower(),
            f"应该检测到问题。stderr: {stderr_output}"
        )


class TestCorrectUsage(TestCase):
    """
    场景：正确使用 - 有同步 + 有 record_stream
    """

    def setUp(self):
        """每个测试前重置并启用 sanitizer"""
        reset_sanitizer()
        setup_sanitizer()

    def tearDown(self):
        """每个测试后重置 sanitizer"""
        reset_sanitizer()

    def test_device_sync_with_record_stream(self):
        """
        正确场景：设备同步 + record_stream
        
        默认流创建 → synchronize() → record_stream() → stream1 使用
        """
        
        x = torch.randn(100, device='npu')
        
        stream1 = torch_npu.npu.Stream()
        
        # 1. 同步（解决数据竞争）
        torch_npu.npu.synchronize()
        
        # 2. record_stream（解决内存复用问题）
        x.record_stream(stream1)
        
        stderr_capture = io.StringIO()
        error_raised = False
        
        with contextlib.redirect_stderr(stderr_capture):
            try:
                with torch_npu.npu.stream(stream1):
                    y = x + 1
                torch_npu.npu.synchronize()
            except Exception as e:
                error_raised = True
        
        stderr_output = stderr_capture.getvalue()
        
        # 正确使用，不应该报错
        self.assertFalse(error_raised, 
            f"正确使用不应报错。stderr: {stderr_output}")

    def test_event_sync_with_record_stream(self):
        """
        正确场景：event 同步 + record_stream
        """
        
        x = torch.randn(100, device='npu')
        
        stream1 = torch_npu.npu.Stream()
        
        # 1. record_stream
        x.record_stream(stream1)
        
        # 2. event 同步
        event = torch_npu.npu.Event()
        event.record()
        
        stderr_capture = io.StringIO()
        error_raised = False
        
        with contextlib.redirect_stderr(stderr_capture):
            try:
                with torch_npu.npu.stream(stream1):
                    stream1.wait_event(event)
                    y = x + 1
                torch_npu.npu.synchronize()
            except Exception as e:
                error_raised = True
        
        stderr_output = stderr_capture.getvalue()
        
        self.assertFalse(error_raised, 
            f"正确使用不应报错。stderr: {stderr_output}")

    def test_multiple_streams_with_sync_and_record_stream(self):
        """
        正确场景：多流使用，都有同步和 record_stream
        """
        
        x = torch.randn(100, device='npu')
        
        stream1 = torch_npu.npu.Stream()
        stream2 = torch_npu.npu.Stream()
        
        # 同步
        torch_npu.npu.synchronize()
        
        # 为每个流调用 record_stream
        x.record_stream(stream1)
        x.record_stream(stream2)
        
        stderr_capture = io.StringIO()
        error_raised = False
        
        with contextlib.redirect_stderr(stderr_capture):
            try:
                with torch_npu.npu.stream(stream1):
                    y1 = x + 1
                
                torch_npu.npu.synchronize()
                
                with torch_npu.npu.stream(stream2):
                    y2 = x + 2
                
                torch_npu.npu.synchronize()
            except Exception as e:
                error_raised = True
        
        stderr_output = stderr_capture.getvalue()
        
        self.assertFalse(error_raised, 
            f"正确使用不应报错。stderr: {stderr_output}")

    def test_same_stream_operations(self):
        """
        正确场景：同一流上的操作，不需要额外同步和 record_stream
        """
        
        x = torch.randn(100, device='npu')
        
        stderr_capture = io.StringIO()
        error_raised = False
        
        with contextlib.redirect_stderr(stderr_capture):
            try:
                # 同一流上的连续操作
                x.add_(1)
                y = x + 1
                z = y * 2
                torch_npu.npu.synchronize()
            except Exception as e:
                error_raised = True
        
        stderr_output = stderr_capture.getvalue()
        
        self.assertFalse(error_raised, 
            f"同一流上的操作不应报错。stderr: {stderr_output}")

    def test_creation_stream_waits_usage_stream(self):
        """
        正确场景：创建流等待使用流，不需要 record_stream
        
        关键理解：
        record_stream 的目的是保证内存生命周期安全。
        
        当创建流等待使用流后：
        - 在张量释放时（通常在创建流上）
        - 创建流会等待使用流完成
        - 内存不会被提前复用
        - 因此不需要 record_stream
        
        这是用户手动保证内存安全的方式。
        
        根据 PyTorch 文档，有两种方式：
        1. creation_stream.wait_stream(usage_stream)
        2. creation_stream.wait_event(event) 其中 event 在 usage_stream 上记录
        """
        
        x = torch.randn(100, device='npu')  # 默认流创建
        
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()
        
        # 使用流等待创建流（解决数据竞争）
        stream1.wait_stream(default_stream)
        
        stderr_capture = io.StringIO()
        error_raised = False
        
        with contextlib.redirect_stderr(stderr_capture):
            try:
                # stream1 使用张量
                with torch_npu.npu.stream(stream1):
                    y = x + 1
                    event = torch_npu.npu.Event()
                    event.record(stream1)
                
                # 关键：创建流（默认流）等待使用流（stream1）
                # 方式1：使用 wait_stream
                default_stream.wait_stream(stream1)
                
                torch_npu.npu.synchronize()
            except Exception as e:
                error_raised = True
        
        stderr_output = stderr_capture.getvalue()
        
        # 创建流等待使用流后，不需要 record_stream
        self.assertFalse(error_raised, 
            f"创建流等待使用流后不需要 record_stream。stderr: {stderr_output}")

    def test_creation_stream_waits_usage_stream_via_event(self):
        """
        正确场景：创建流通过 wait_event 等待使用流，不需要 record_stream
        
        与 test_creation_stream_waits_usage_stream 类似，但使用 wait_event 方式。
        
        根据 PyTorch 文档：
        "You can safely use tensors allocated on side streams without record_stream;
        you must manually ensure that any non-creation stream uses of a tensor are
        synced back to the creation stream before you deallocate the tensor."
        
        使用 event 同步是另一种手动保证内存安全的方式。
        """
        
        x = torch.randn(100, device='npu')  # 默认流创建
        
        stream1 = torch_npu.npu.Stream()
        default_stream = torch_npu.npu.default_stream()
        
        # 使用流等待创建流（解决数据竞争）
        stream1.wait_stream(default_stream)
        
        stderr_capture = io.StringIO()
        error_raised = False
        
        with contextlib.redirect_stderr(stderr_capture):
            try:
                # stream1 使用张量
                with torch_npu.npu.stream(stream1):
                    y = x + 1
                    event = torch_npu.npu.Event()
                    event.record(stream1)
                
                # 关键：创建流（默认流）等待使用流（stream1）
                # 方式2：使用 wait_event
                default_stream.wait_event(event)
                
                torch_npu.npu.synchronize()
            except Exception as e:
                error_raised = True
        
        stderr_output = stderr_capture.getvalue()
        
        # 创建流通过 wait_event 等待使用流后，不需要 record_stream
        self.assertFalse(error_raised, 
            f"创建流通过 wait_event 等待使用流后不需要 record_stream。stderr: {stderr_output}")

    def test_correct_complex_scenario(self):
        """
        正确场景：复杂场景 - 多张量多流，正确使用
        """
        
        a = torch.randn(50, device='npu')
        b = torch.randn(50, device='npu')
        c = torch.randn(50, device='npu')
        
        stream1 = torch_npu.npu.Stream()
        stream2 = torch_npu.npu.Stream()
        
        # 1. 同步
        torch_npu.npu.synchronize()
        
        # 2. record_stream
        a.record_stream(stream1)
        b.record_stream(stream1)
        b.record_stream(stream2)
        c.record_stream(stream2)
        
        stderr_capture = io.StringIO()
        error_raised = False
        
        with contextlib.redirect_stderr(stderr_capture):
            try:
                with torch_npu.npu.stream(stream1):
                    x = a + b
                
                torch_npu.npu.synchronize()
                
                with torch_npu.npu.stream(stream2):
                    y = b + c
                
                torch_npu.npu.synchronize()
            except Exception as e:
                error_raised = True
        
        stderr_output = stderr_capture.getvalue()
        
        self.assertFalse(error_raised, 
            f"正确使用不应报错。stderr: {stderr_output}")


class TestProducerConsumerPattern(TestCase):
    """
    场景：生产者-消费者模式
    """

    def setUp(self):
        """每个测试前重置并启用 sanitizer"""
        reset_sanitizer()
        setup_sanitizer()

    def tearDown(self):
        """每个测试后重置 sanitizer"""
        reset_sanitizer()

    def test_producer_consumer_no_record_stream(self):
        """
        错误场景：生产者-消费者模式，缺少 record_stream
        """
        
        buffer = torch.randn(1000, device='npu')
        
        producer_stream = torch_npu.npu.Stream()
        consumer_stream = torch_npu.npu.Stream()
        
        stderr_capture = io.StringIO()
        error_detected = False
        
        with contextlib.redirect_stderr(stderr_capture):
            try:
                # 生产者写入
                with torch_npu.npu.stream(producer_stream):
                    buffer.copy_(torch.ones_like(buffer))
                
                # 消费者读取（无同步，无 record_stream）
                with torch_npu.npu.stream(consumer_stream):
                    result = buffer.sum()
                
                torch_npu.npu.synchronize()
            except Exception as e:
                error_detected = True
        
        stderr_output = stderr_capture.getvalue()
        
        self.assertTrue(
            error_detected or "race" in stderr_output.lower() 
            or "record_stream" in stderr_output.lower(),
            f"应该检测到问题。stderr: {stderr_output}"
        )

    def test_producer_consumer_correct(self):
        """
        正确场景：生产者-消费者模式，正确使用同步和 record_stream
        
        正确流程：
        1. 默认流创建 buffer
        2. 同步确保创建完成
        3. record_stream 防止内存复用
        4. 生产者写入，record event
        5. 消费者 wait event 后读取
        """
        
        buffer = torch.randn(1000, device='npu')
        
        producer_stream = torch_npu.npu.Stream()
        consumer_stream = torch_npu.npu.Stream()
        
        # 1. 同步：确保默认流的创建操作完成
        torch_npu.npu.synchronize()
        
        # 2. record_stream：防止内存复用
        buffer.record_stream(producer_stream)
        buffer.record_stream(consumer_stream)
        
        stderr_capture = io.StringIO()
        error_raised = False
        
        with contextlib.redirect_stderr(stderr_capture):
            try:
                # 3. 生产者写入
                with torch_npu.npu.stream(producer_stream):
                    buffer.copy_(torch.ones_like(buffer))
                    event = torch_npu.npu.Event()
                    event.record(producer_stream)
                
                # 4. 消费者等待后读取
                with torch_npu.npu.stream(consumer_stream):
                    consumer_stream.wait_event(event)
                    result = buffer.sum()
                
                torch_npu.npu.synchronize()
            except Exception as e:
                error_raised = True
        
        stderr_output = stderr_capture.getvalue()
        
        self.assertFalse(error_raised, 
            f"正确使用不应报错。stderr: {stderr_output}")


class TestSanitizerDisabled(TestCase):
    """
    场景：sanitizer 关闭时的行为
    """

    def setUp(self):
        """每个测试前确保 sanitizer 关闭"""
        reset_sanitizer()
        # 不调用 setup_sanitizer()，确保 sanitizer 关闭
        os.environ.pop('TORCH_NPU_SANITIZER', None)
        os.environ.pop('TORCH_NPU_SANITIZER_CHECK_RECORD_STREAM', None)

    def tearDown(self):
        """每个测试后重置"""
        pass

    def test_sanitizer_disabled_no_errors(self):
        """
        场景：sanitizer 关闭时，即使有问题也不报错
        """
        # 确保 sanitizer 关闭
        os.environ.pop('TORCH_NPU_SANITIZER', None)
        os.environ.pop('TORCH_NPU_SANITIZER_CHECK_RECORD_STREAM', None)
        
        x = torch.randn(100, device='npu')
        stream = torch_npu.npu.Stream()
        
        stderr_capture = io.StringIO()
        error_raised = False
        
        with contextlib.redirect_stderr(stderr_capture):
            try:
                # 跨流使用，但 sanitizer 关闭
                with torch_npu.npu.stream(stream):
                    y = x + 1
                torch_npu.npu.synchronize()
            except Exception as e:
                error_raised = True
        
        # sanitizer 关闭时，不应该抛出 sanitizer 相关错误
        self.assertFalse(
            error_raised and "sanitizer" in str(e).lower(),
            "sanitizer 关闭时不应报错"
        )


class TestEdgeCases(TestCase):
    """
    场景：边界情况
    """

    def setUp(self):
        """每个测试前重置并启用 sanitizer"""
        reset_sanitizer()
        setup_sanitizer()

    def tearDown(self):
        """每个测试后重置 sanitizer"""
        reset_sanitizer()

    def test_record_stream_before_creation(self):
        """
        边界场景：在首次使用前调用 record_stream
        """
        
        x = torch.randn(100, device='npu')
        
        stream1 = torch_npu.npu.Stream()
        stream2 = torch_npu.npu.Stream()
        
        # 同步
        torch_npu.npu.synchronize()
        
        # 在首次跨流使用前调用 record_stream
        x.record_stream(stream2)
        
        stderr_capture = io.StringIO()
        error_raised = False
        
        with contextlib.redirect_stderr(stderr_capture):
            try:
                with torch_npu.npu.stream(stream1):
                    y = x + 1
                
                torch_npu.npu.synchronize()
                
                with torch_npu.npu.stream(stream2):
                    z = x + 2
                
                torch_npu.npu.synchronize()
            except Exception as e:
                error_raised = True
        
        stderr_output = stderr_capture.getvalue()

    def test_tensor_reuse_after_deallocation(self):
        """
        边界场景：张量释放后内存复用
        """
        
        # 创建并释放张量
        x = torch.randn(100, device='npu')
        ptr = x.data_ptr()
        del x
        
        # 创建新张量（可能复用相同内存）
        y = torch.randn(100, device='npu')
        
        stream = torch_npu.npu.Stream()
        
        stderr_capture = io.StringIO()
        error_raised = False
        
        with contextlib.redirect_stderr(stderr_capture):
            try:
                torch_npu.npu.synchronize()
                y.record_stream(stream)
                with torch_npu.npu.stream(stream):
                    z = y + 1
                torch_npu.npu.synchronize()
            except Exception as e:
                error_raised = True
        
        stderr_output = stderr_capture.getvalue()
        
        self.assertFalse(error_raised, 
            f"正确使用不应报错。stderr: {stderr_output}")

    def test_empty_operations(self):
        """
        边界场景：空操作
        """
        
        stderr_capture = io.StringIO()
        error_raised = False
        
        with contextlib.redirect_stderr(stderr_capture):
            try:
                stream = torch_npu.npu.Stream()
                with torch_npu.npu.stream(stream):
                    pass
                torch_npu.npu.synchronize()
            except Exception as e:
                error_raised = True
        
        self.assertFalse(error_raised, "空操作不应报错")


if __name__ == "__main__":
    run_tests()
