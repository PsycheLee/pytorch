# Owner(s): ["module: tests"]

import gc
import sys
import unittest

import torch
from torch.testing._internal.common_utils import NoTest, run_tests, TestCase


if not torch.accelerator.is_available():
    print("No available accelerator detected, skipping tests", file=sys.stderr)
    TestCase = NoTest  # noqa: F811
    sys.exit()


class TestAccelerator(TestCase):
    def test_current_accelerator(self):
        self.assertTrue(torch.accelerator.is_available())
        accelerators = ["cuda", "xpu", "mps", "npu"]
        for accelerator in accelerators:
            if torch.get_device_module(accelerator).is_available():
                self.assertEqual(
                    torch.accelerator.current_accelerator().type, accelerator
                )
                self.assertIsNone(torch.accelerator.current_accelerator().index)
                with self.assertRaisesRegex(
                    ValueError, "doesn't match the current accelerator"
                ):
                    torch.accelerator.set_device_index("cpu")

    def test_generic_stream_behavior(self):
        s1 = torch.Stream()
        s2 = torch.Stream()
        torch.accelerator.set_stream(s1)
        self.assertEqual(torch.accelerator.current_stream(), s1)
        event = torch.Event()
        a = torch.randn(1000)
        b = torch.randn(1000)
        c = a + b
        torch.accelerator.set_stream(s2)
        self.assertEqual(torch.accelerator.current_stream(), s2)
        a_acc = a.to(torch.accelerator.current_accelerator(), non_blocking=True)
        b_acc = b.to(torch.accelerator.current_accelerator(), non_blocking=True)
        torch.accelerator.set_stream(s1)
        self.assertEqual(torch.accelerator.current_stream(), s1)
        event.record(s2)
        event.synchronize()
        c_acc = a_acc + b_acc
        event.record(s2)
        torch.accelerator.synchronize()
        self.assertTrue(event.query())
        self.assertEqual(c_acc.cpu(), c)

    def test_current_stream_query(self):
        s = torch.accelerator.current_stream()
        self.assertEqual(torch.accelerator.current_stream(s.device), s)
        self.assertEqual(torch.accelerator.current_stream(s.device.index), s)
        self.assertEqual(torch.accelerator.current_stream(str(s.device)), s)
        other_device = torch.device("cpu")
        with self.assertRaisesRegex(
            ValueError, "doesn't match the current accelerator"
        ):
            torch.accelerator.current_stream(other_device)

    def test_stream_context_manager(self):
        prev_stream = torch.accelerator.current_stream()
        with torch.Stream() as s:
            self.assertEqual(torch.accelerator.current_stream(), s)
        self.assertEqual(torch.accelerator.current_stream(), prev_stream)

    def test_pin_memory_on_non_blocking_copy(self):
        t_acc = torch.randn(100).to(torch.accelerator.current_accelerator())
        t_host = t_acc.to("cpu", non_blocking=True)
        torch.accelerator.synchronize()
        self.assertTrue(t_host.is_pinned())
        self.assertEqual(t_acc.cpu(), t_host)

    def test_generic_event_behavior(self):
        event1 = torch.Event(enable_timing=False)
        event2 = torch.Event(enable_timing=False)
        with self.assertRaisesRegex(
            ValueError,
            "Both events must be created with argument 'enable_timing=True'",
        ):
            event1.elapsed_time(event2)

        event1 = torch.Event(enable_timing=True)
        event2 = torch.Event(enable_timing=True)
        with self.assertRaisesRegex(
            ValueError,
            "Both events must be recorded before calculating elapsed time",
        ):
            event1.elapsed_time(event2)

        # check default value of enable_timing: False
        event1 = torch.Event()
        event2 = torch.Event()
        with self.assertRaisesRegex(
            ValueError,
            "Both events must be created with argument 'enable_timing=True'",
        ):
            event1.elapsed_time(event2)

    def test_event_elapsed_time(self):
        start_event = torch.Event(enable_timing=True)
        end_event = torch.Event(enable_timing=True)
        start_event.record()
        x = torch.randn(1000, 1000, device='npu')
        y = torch.randn(1000, 1000, device='npu')
        z = torch.matmul(x, y)
        end_event.record()
        torch.npu.synchronize()
        ms = start_event.elapsed_time(end_event)
        self.assertGreater(ms, 0)

    def test_memory_interfaces_smoke(self):
        acc = torch.accelerator.current_accelerator()
        tmp = torch.randn(10, device=acc)
        torch.accelerator.empty_cache()
        torch.accelerator.memory.empty_host_cache()
        stats = torch.accelerator.memory_stats()
        self.assertIsInstance(stats, dict)
        allocated = torch.accelerator.memory_allocated()
        self.assertIsInstance(allocated, int)
        max_allocated = torch.accelerator.max_memory_allocated()
        self.assertIsInstance(max_allocated, int)
        reserved = torch.accelerator.memory_reserved()
        self.assertIsInstance(reserved, int)
        max_reserved = torch.accelerator.max_memory_reserved()
        self.assertIsInstance(max_reserved, int)
        free_mem, total_mem = torch.accelerator.get_memory_info()
        self.assertIsInstance(free_mem, int)
        self.assertIsInstance(total_mem, int)
        torch.accelerator.reset_peak_memory_stats()
        torch.accelerator.reset_accumulated_memory_stats()
        del tmp
        gc.collect()
        torch.accelerator.empty_cache()

    def test_empty_cache(self):
        acc = torch.accelerator.current_accelerator()
        tmp = torch.randn(1024, device=acc)
        del tmp
        gc.collect()
        reserved_before = torch.accelerator.memory_reserved()
        torch.accelerator.empty_cache()
        reserved_after = torch.accelerator.memory_reserved()
        self.assertLessEqual(reserved_after, reserved_before)

    def test_empty_host_cache(self):
        torch.accelerator.memory.empty_host_cache()

    def test_memory_allocated(self):
        acc = torch.accelerator.current_accelerator()
        torch.accelerator.empty_cache()
        torch.accelerator.reset_peak_memory_stats()
        torch.accelerator.reset_accumulated_memory_stats()
        allocated_before = torch.accelerator.memory_allocated()
        tmp = torch.randn(256, device=acc)
        allocated_after = torch.accelerator.memory_allocated()
        self.assertGreater(allocated_after, allocated_before)
        del tmp
        gc.collect()
        torch.accelerator.empty_cache()
        allocated_after_free = torch.accelerator.memory_allocated()
        self.assertLessEqual(allocated_after_free, allocated_after)

    def test_max_memory_allocated(self):
        acc = torch.accelerator.current_accelerator()
        torch.accelerator.reset_peak_memory_stats()
        max_before = torch.accelerator.max_memory_allocated()
        tmp = torch.randn(1024, device=acc)
        max_during = torch.accelerator.max_memory_allocated()
        self.assertGreater(max_during, max_before)
        del tmp
        gc.collect()
        torch.accelerator.empty_cache()
        max_after_free = torch.accelerator.max_memory_allocated()
        self.assertEqual(max_after_free, max_during)
        torch.accelerator.reset_peak_memory_stats()
        max_after_reset = torch.accelerator.max_memory_allocated()
        self.assertLess(max_after_reset, max_during)

    def test_memory_reserved(self):
        acc = torch.accelerator.current_accelerator()
        torch.accelerator.empty_cache()
        reserved_before = torch.accelerator.memory_reserved()
        tmp = torch.randn(1024, device=acc)
        reserved_after = torch.accelerator.memory_reserved()
        self.assertGreaterEqual(reserved_after, reserved_before)
        del tmp
        gc.collect()
        torch.accelerator.empty_cache()
        reserved_after_free = torch.accelerator.memory_reserved()
        self.assertLessEqual(reserved_after_free, reserved_after)

    def test_max_memory_reserved(self):
        acc = torch.accelerator.current_accelerator()
        torch.accelerator.reset_peak_memory_stats()
        max_before = torch.accelerator.max_memory_reserved()
        tmp = torch.randn(1024, device=acc)
        max_during = torch.accelerator.max_memory_reserved()
        self.assertGreaterEqual(max_during, max_before)
        del tmp
        gc.collect()
        torch.accelerator.empty_cache()
        max_after_free = torch.accelerator.max_memory_reserved()
        self.assertEqual(max_after_free, max_during)
        torch.accelerator.reset_peak_memory_stats()
        max_after_reset = torch.accelerator.max_memory_reserved()
        self.assertLessEqual(max_after_reset, max_during)

    def test_memory_stats(self):
        acc = torch.accelerator.current_accelerator()
        tmp = torch.randn(100, device=acc)
        del tmp
        gc.collect()
        self.assertTrue(torch._C._accelerator_isAllocatorInitialized())
        torch.accelerator.empty_cache()

        pool_type = ["all", "small_pool", "large_pool"]
        metric_type = ["peak", "current", "allocated", "freed"]
        stats_type = [
            "allocated_bytes",
            "reserved_bytes",
            "active_bytes",
            "requested_bytes",
        ]
        mem_stats = torch.accelerator.memory_stats()
        expected_stats = [
            f"{st}.{pt}.{mt}"
            for st in stats_type
            for pt in pool_type
            for mt in metric_type
        ]
        missing_stats = [stat for stat in expected_stats if stat not in mem_stats]
        self.assertEqual(
            len(missing_stats),
            0,
            f"Missing expected memory statistics: {missing_stats}",
        )

        self.assertIn("num_alloc_retries", mem_stats)
        self.assertIn("num_ooms", mem_stats)
        self.assertIn("num_sync_all_streams", mem_stats)
        self.assertIn("num_device_alloc", mem_stats)
        self.assertIn("num_device_free", mem_stats)

        prev_allocated = torch.accelerator.memory_allocated()
        prev_reserved = torch.accelerator.memory_reserved()
        prev_max_allocated = torch.accelerator.max_memory_allocated()
        prev_max_reserved = torch.accelerator.max_memory_reserved()
        self.assertGreaterEqual(prev_allocated, 0)
        self.assertGreaterEqual(prev_reserved, 0)
        self.assertGreater(prev_max_allocated, 0)
        self.assertGreater(prev_max_reserved, 0)
        tmp = torch.ones(256, device=acc)
        self.assertGreater(torch.accelerator.memory_allocated(), prev_allocated)
        self.assertGreaterEqual(torch.accelerator.memory_reserved(), prev_reserved)
        del tmp
        gc.collect()
        torch.accelerator.empty_cache()
        torch.accelerator.reset_peak_memory_stats()
        self.assertEqual(torch.accelerator.memory_allocated(), prev_allocated)
        self.assertEqual(torch.accelerator.memory_reserved(), prev_reserved)
        torch.accelerator.reset_accumulated_memory_stats()
        prev_max_allocated = torch.accelerator.max_memory_allocated()
        prev_max_reserved = torch.accelerator.max_memory_reserved()
        prev_active_current = torch.accelerator.memory_stats()[
            "active_bytes.all.current"
        ]
        tmp = torch.randn(256, device=acc)
        self.assertGreater(
            torch.accelerator.memory_stats()["active_bytes.all.current"],
            prev_active_current,
        )
        freed_after_alloc = torch.accelerator.memory_stats()["active_bytes.all.freed"]
        allocated_after_alloc = torch.accelerator.memory_stats()["active_bytes.all.allocated"]
        self.assertLess(freed_after_alloc, allocated_after_alloc)
        del tmp
        gc.collect()
        torch.accelerator.empty_cache()
        self.assertEqual(
            torch.accelerator.memory_stats()["active_bytes.all.current"],
            prev_active_current,
        )
        self.assertGreater(
            torch.accelerator.memory_stats()["active_bytes.all.freed"], 0
        )
        torch.accelerator.reset_peak_memory_stats()
        self.assertEqual(torch.accelerator.max_memory_allocated(), prev_max_allocated)
        self.assertEqual(torch.accelerator.max_memory_reserved(), prev_max_reserved)

    def test_reset_peak_memory_stats(self):
        acc = torch.accelerator.current_accelerator()
        tmp = torch.randn(1024, device=acc)
        del tmp
        gc.collect()
        torch.accelerator.empty_cache()
        current_allocated = torch.accelerator.memory_allocated()
        current_reserved = torch.accelerator.memory_reserved()
        torch.accelerator.reset_peak_memory_stats()
        self.assertEqual(torch.accelerator.max_memory_allocated(), current_allocated)
        self.assertEqual(torch.accelerator.max_memory_reserved(), current_reserved)

    def test_reset_accumulated_memory_stats(self):
        acc = torch.accelerator.current_accelerator()
        tmp = torch.randn(1024, device=acc)
        del tmp
        gc.collect()
        torch.accelerator.empty_cache()
        torch.accelerator.reset_accumulated_memory_stats()
        stats = torch.accelerator.memory_stats()
        self.assertEqual(stats.get("allocated_bytes.all.allocated", -1), 0)
        self.assertEqual(stats.get("allocated_bytes.all.freed", -1), 0)
        self.assertEqual(stats.get("reserved_bytes.all.allocated", -1), 0)
        self.assertEqual(stats.get("reserved_bytes.all.freed", -1), 0)

    def test_get_memory_info(self):
        free_bytes, total_bytes = torch.accelerator.get_memory_info()
        self.assertGreaterEqual(free_bytes, 0)
        self.assertGreaterEqual(total_bytes, 0)
        self.assertGreater(total_bytes, free_bytes)

    def test_memory_stats_consistency_with_npu(self):
        acc_stats = torch.accelerator.memory_stats()
        npu_stats = torch.npu.memory_stats()
        self.assertEqual(
            acc_stats.get("allocated_bytes.all.current", 0),
            npu_stats.get("allocated_bytes.all.current", 0),
        )
        self.assertEqual(
            acc_stats.get("reserved_bytes.all.current", 0),
            npu_stats.get("reserved_bytes.all.current", 0),
        )


if __name__ == "__main__":
    run_tests()
