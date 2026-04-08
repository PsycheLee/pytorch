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
from torch_npu.testing.common_utils import SupportedDevices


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

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    @torch.no_grad()
    def test_pin_memory_during_capture(self):
        """capture 期间调用 pin_memory() 不崩溃，能正常 replay 并得到正确结果。"""
        s = torch.npu.Stream()
        with torch.npu.stream(s):
            warm = torch.ones(64, device="npu")
            _ = warm * 2
        torch.npu.synchronize()

        g = torch.npu.NPUGraph()
        with torch.npu.graph(g, stream=s):
            x = torch.ones(64, device="npu")
            cpu_tensor = torch.ones(64)
            pinned = cpu_tensor.pin_memory()
            y = x + 1

        g.replay()
        torch.npu.synchronize()
        self.assertTrue(pinned.is_pinned())
        self.assertEqual(y.cpu(), torch.full((64,), 2.0))

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    @torch.no_grad()
    def test_pin_memory_address_stable_across_replays(self):
        """The pinned tensor's data_ptr() must remain valid across multiple replays.

        Verifies that capture-time allocated pinned blocks are not freed/reused
        between replays, which would corrupt the captured cudaMemcpyAsync ops.
        """
        s = torch.npu.Stream()
        with torch.npu.stream(s):
            warm = torch.ones(64, device="npu")
            _ = warm * 2
        torch.npu.synchronize()

        g = torch.npu.NPUGraph()
        with torch.npu.graph(g, stream=s):
            pinned = torch.ones(64).pin_memory()
            x = torch.ones(64, device="npu")
            y = x + 1

        captured_ptr = pinned.data_ptr()
        self.assertNotEqual(captured_ptr, 0)
        self.assertTrue(pinned.is_pinned())

        # Multiple replays must not invalidate the pinned tensor's address
        for _ in range(5):
            g.replay()
            torch.npu.synchronize()
            self.assertEqual(pinned.data_ptr(), captured_ptr)
            self.assertTrue(pinned.is_pinned())

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    @torch.no_grad()
    def test_pin_memory_no_use_reusable(self):
        """capture 期间分配但未使用的 block 可以被回收（alloc/del/alloc 模式不崩溃）。"""
        s = torch.npu.Stream()
        g = torch.npu.NPUGraph()

        with torch.npu.stream(s):
            warm = torch.ones(64, device="npu")
            _ = warm * 2
        torch.npu.synchronize()

        with torch.npu.graph(g, stream=s):
            x = torch.ones(64, device="npu")
            t1 = torch.ones(64).pin_memory()
            self.assertTrue(t1.is_pinned())
            del t1
            t2 = torch.ones(64).pin_memory()
            y = x + 1

        g.replay()
        torch.npu.synchronize()
        self.assertTrue(t2.is_pinned())
        self.assertEqual(y.shape, torch.Size([64]))

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    @torch.no_grad()
    def test_two_graphs_shared_pool(self):
        """两个 graph 共享同一 pool，pin_memory 都正常工作。"""
        s = torch.npu.Stream()
        pool = torch.npu.graph_pool_handle()

        g1 = torch.npu.NPUGraph()
        g2 = torch.npu.NPUGraph()

        with torch.npu.stream(s):
            warm = torch.ones(64, device="npu")
            _ = warm * 2
        torch.npu.synchronize()

        with torch.npu.graph(g1, stream=s, pool=pool):
            x1 = torch.ones(64, device="npu")
            t1 = torch.ones(64).pin_memory()
            y1 = x1 + 1

        with torch.npu.graph(g2, stream=s, pool=pool):
            x2 = torch.ones(64, device="npu")
            t2 = torch.ones(64).pin_memory()
            y2 = x2 + 2

        g1.replay()
        g2.replay()
        torch.npu.synchronize()
        self.assertTrue(t1.is_pinned())
        self.assertTrue(t2.is_pinned())
        self.assertEqual(y1.shape, torch.Size([64]))
        self.assertEqual(y2.shape, torch.Size([64]))

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    @torch.no_grad()
    def test_pageable_memory_copy_during_capture(self):
        """未 pin 的 host memory 在 capture 期间做 H2D 不崩溃。

        PTA 的 process_non_blocking_copy 会强制同步处理 pageable host memory，
        所以即使在 capture region 中调用 .npu(non_blocking=True) 也应当安全完成。
        """
        s = torch.npu.Stream()
        with torch.npu.stream(s):
            warm = torch.ones(64, device="npu")
            _ = warm * 2
        torch.npu.synchronize()

        g = torch.npu.NPUGraph()
        with torch.npu.graph(g, stream=s):
            cpu_tensor = torch.ones(64)  # not pinned
            npu_tensor = cpu_tensor.npu(non_blocking=True)
            out = npu_tensor + 1

        g.replay()
        torch.npu.synchronize()
        self.assertEqual(out.cpu(), torch.full((64,), 2.0))

    @SupportedDevices(['Ascend910B', 'Ascend910_93'])
    @torch.no_grad()
    def test_capture_works_with_default_config(self):
        """End-to-end smoke test under default allocator config.

        Note: We cannot test the expandable_segments error path here because
        setAllocator() in NPUCachingHostAllocator uses std::call_once and
        cannot be reconfigured at runtime within the same process.
        """
        s = torch.npu.Stream()
        with torch.npu.stream(s):
            warm = torch.ones(64, device="npu")
            _ = warm * 2
        torch.npu.synchronize()

        g = torch.npu.NPUGraph()
        with torch.npu.graph(g, stream=s):
            x = torch.ones(64, device="npu")
            pinned = torch.zeros(64).pin_memory()
            y = x + 1

        g.replay()
        torch.npu.synchronize()
        self.assertTrue(pinned.is_pinned())
        self.assertEqual(y.cpu(), torch.full((64,), 2.0))


if __name__ == "__main__":
    run_tests()
