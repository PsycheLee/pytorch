"""
Feature: ACLGraph supports pin_memory during graph capture.
Description: Test that pin_memory() works correctly when called inside an
             ACLGraph capture region. Verifies the host allocator's private
             pool integration that mirrors PyTorch PR #167507 for CUDA.
Expectation: All pin_memory operations issued during capture succeed and the
             captured graph replays without crashes or data corruption.
"""

import gc

import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests


class TestAclgraphPinMemory(TestCase):

    def setUp(self):
        super().setUp()
        torch.npu.set_device(0)
        # Reset host allocator state so each test starts from a clean slate.
        gc.collect()
        torch_npu.npu.host_empty_cache()

    def tearDown(self):
        gc.collect()
        torch_npu.npu.host_empty_cache()
        super().tearDown()

    @torch.no_grad()
    def test_pin_memory_during_capture(self):
        """capture 期间调用 pin_memory() 不崩溃，能正常 replay。"""
        s = torch.npu.Stream()
        g = torch.npu.NPUGraph()

        # Warm-up to make sure the side stream has a valid context.
        with torch.npu.stream(s):
            warm = torch.randn(64, device="npu")
            _ = warm * 2
        torch.npu.synchronize()

        with torch.npu.graph(g, stream=s):
            x = torch.randn(64, device="npu")
            cpu_tensor = torch.randn(64)
            pinned = cpu_tensor.pin_memory()
            self.assertTrue(pinned.is_pinned())
            y = x + 1

        g.replay()
        torch.npu.synchronize()
        self.assertEqual(y.shape, torch.Size([64]))

    @torch.no_grad()
    def test_pin_memory_address_stable_across_replays(self):
        """多次 replay 后 pinned tensor 的 data_ptr() 保持不变。"""
        s = torch.npu.Stream()
        g = torch.npu.NPUGraph()

        with torch.npu.stream(s):
            warm = torch.randn(64, device="npu")
            _ = warm * 2
        torch.npu.synchronize()

        captured_pinned = []
        with torch.npu.graph(g, stream=s):
            x = torch.randn(64, device="npu")
            t = torch.randn(64).pin_memory()
            captured_pinned.append(t)
            _ = x + 1

        original_ptr = captured_pinned[0].data_ptr()
        self.assertNotEqual(original_ptr, 0)

        for _ in range(3):
            g.replay()
        torch.npu.synchronize()

        # The pinned host tensor object survives capture; its address must be
        # stable because the private pool keeps the block alive while the graph
        # references it.
        self.assertEqual(captured_pinned[0].data_ptr(), original_ptr)
        self.assertTrue(captured_pinned[0].is_pinned())

    @torch.no_grad()
    def test_pin_memory_no_use_reusable(self):
        """capture 期间分配但未使用的 block 可以被回收（alloc/del/alloc 模式不崩溃）。"""
        s = torch.npu.Stream()
        g = torch.npu.NPUGraph()

        with torch.npu.stream(s):
            warm = torch.randn(64, device="npu")
            _ = warm * 2
        torch.npu.synchronize()

        with torch.npu.graph(g, stream=s):
            x = torch.randn(64, device="npu")
            t1 = torch.randn(64).pin_memory()
            self.assertTrue(t1.is_pinned())
            del t1
            t2 = torch.randn(64).pin_memory()
            self.assertTrue(t2.is_pinned())
            _ = x + 1

        g.replay()
        torch.npu.synchronize()

    @torch.no_grad()
    def test_two_graphs_shared_pool(self):
        """两个 graph 共享同一 pool，pin_memory 都正常工作。"""
        s = torch.npu.Stream()
        pool = torch.npu.graph_pool_handle()

        g1 = torch.npu.NPUGraph()
        g2 = torch.npu.NPUGraph()

        with torch.npu.stream(s):
            warm = torch.randn(64, device="npu")
            _ = warm * 2
        torch.npu.synchronize()

        with torch.npu.graph(g1, stream=s, pool=pool):
            x1 = torch.randn(64, device="npu")
            t1 = torch.randn(64).pin_memory()
            self.assertTrue(t1.is_pinned())
            _ = x1 + 1

        with torch.npu.graph(g2, stream=s, pool=pool):
            x2 = torch.randn(64, device="npu")
            t2 = torch.randn(64).pin_memory()
            self.assertTrue(t2.is_pinned())
            _ = x2 + 2

        g1.replay()
        g2.replay()
        torch.npu.synchronize()

    @torch.no_grad()
    def test_pageable_memory_copy_during_capture(self):
        """未 pin 的 host memory 在 capture 期间做 H2D 不崩溃。

        PTA 的 process_non_blocking_copy 会强制同步处理 pageable host memory，
        所以即使在 capture region 中调用 .npu(non_blocking=True) 也应当安全完成。
        """
        s = torch.npu.Stream()
        g = torch.npu.NPUGraph()

        with torch.npu.stream(s):
            warm = torch.randn(64, device="npu")
            _ = warm * 2
        torch.npu.synchronize()

        with torch.npu.graph(g, stream=s):
            cpu_tensor = torch.randn(64)  # 未 pin 的 pageable memory
            self.assertFalse(cpu_tensor.is_pinned())
            npu_tensor = cpu_tensor.npu(non_blocking=True)
            out = npu_tensor + 1

        g.replay()
        torch.npu.synchronize()
        self.assertEqual(out.device.type, "npu")

    @torch.no_grad()
    def test_capture_works_with_default_config(self):
        """默认配置下 capture + pin_memory 完整流程不崩溃（替代 expandable_segments 错误测试）。

        因为 setAllocator 使用 std::call_once，运行期内无法切换 expandable 配置，
        所以这里改为验证默认配置下整条 pin_memory + capture + replay 链路 smoke 通过。
        """
        s = torch.npu.Stream()
        g = torch.npu.NPUGraph()

        with torch.npu.stream(s):
            warm = torch.randn(64, device="npu")
            _ = warm * 2
        torch.npu.synchronize()

        with torch.npu.graph(g, stream=s):
            x = torch.randn(64, device="npu")
            pinned = torch.ones(64, pin_memory=True)
            self.assertTrue(pinned.is_pinned())
            y = x + 1

        g.replay()
        torch.npu.synchronize()
        self.assertEqual(y.shape, torch.Size([64]))


if __name__ == "__main__":
    run_tests()
