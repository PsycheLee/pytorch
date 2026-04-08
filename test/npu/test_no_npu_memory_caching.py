import gc
import os

from torch.testing._internal.common_utils import TEST_PRIVATEUSE1, NoTest
from torch_npu.testing.testcase import TestCase, run_tests


if not TEST_PRIVATEUSE1:
    # Match existing test style: if NPU isn't available, skip everything.
    TestCase = NoTest  # noqa: F811


os.environ["PYTORCH_NO_NPU_MEMORY_CACHING"] = "1"

import torch  # noqa: E402
import torch_npu  # noqa: E402


class TestNoNpuMemoryCaching(TestCase):
    def test_aclgraph_capture_reset_releases_reserved(self):
        # With PYTORCH_NO_NPU_MEMORY_CACHING=1, capture-time allocations must still go through
        # caching semantics for address stability, but when the graph is reset/destroyed,
        # the pool should release physical memory promptly.
        torch.npu.set_device(0)
        torch_npu.npu.empty_cache()
        gc.collect()
        torch_npu.npu.synchronize()

        g = torch_npu.npu.NPUGraph()
        graph_pool_id = g.pool()

        x = torch.empty((512, 512), device="npu", dtype=torch.float32)
        y = torch.empty((512, 512), device="npu", dtype=torch.float32)
        torch_npu.npu.synchronize()
        before = int(torch_npu.npu.memory_reserved())

        def snapshot_graph_segments():
            # Filter allocator segments which belong to this NPUGraph private pool.
            segs = torch_npu.npu.memory_snapshot()
            return [s for s in segs if s.get("segment_pool_id") == graph_pool_id]

        def count_active_allocated(segs):
            cnt = 0
            for s in segs:
                for b in s.get("blocks", []):
                    if b.get("state") == "active_allocated":
                        cnt += 1
            return cnt

        _ = snapshot_graph_segments()  # warm up snapshot path
        s0 = torch_npu.npu.Stream()
        s0.wait_stream(torch_npu.npu.current_stream())
        with torch_npu.npu.stream(s0):
            g.capture_begin()
            z = x @ y
            g.capture_end()

        torch_npu.npu.synchronize()
        mid = int(torch_npu.npu.memory_reserved())

        segs_mid = snapshot_graph_segments()
        active_allocated_mid = count_active_allocated(segs_mid)
        # The key property: capture-time allocations must land in graph pool, not just eager pool.
        self.assertGreater(len(segs_mid), 0, "No segments found in graph pool after capture.")
        self.assertGreater(active_allocated_mid, 0, "No active blocks found in graph pool after capture.")
        self.assertTrue(any(s.get("segment_type") in ("small", "large") for s in segs_mid))

        del z
        gc.collect()
        torch_npu.npu.synchronize()

        g.reset()
        del g
        gc.collect()
        torch_npu.npu.synchronize()
        after = int(torch_npu.npu.memory_reserved())

        segs_after = snapshot_graph_segments()
        active_allocated_after = count_active_allocated(segs_after)
        # After reset, graph pool should be released promptly in no-cache mode.
        self.assertEqual(active_allocated_after, 0, "Graph pool still has active_allocated blocks after reset.")

        capture_min_inc = 1 * 1024 * 1024  # 1MiB
        graph_tol = 2 * 1024 * 1024  # 2MiB

        self.assertGreaterEqual(mid - before, capture_min_inc)
        self.assertGreater(mid, after)
        self.assertLessEqual(after - before, graph_tol)


if __name__ == "__main__":
    run_tests()

