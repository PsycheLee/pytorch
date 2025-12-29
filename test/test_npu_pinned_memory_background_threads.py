import time
import statistics
import torch
from torch.testing._internal.common_utils import TestCase, run_tests, instantiate_parametrized_tests, parametrize

torch.manual_seed(0)

DEVICE = "npu"
ALLOC_SIZE = 1024 * 64 # pinned memory
ITERS = 2000

class TestPinnedMemoryBackgroundThreads(TestCase):
    @staticmethod
    def copy_tensor(iter=200):
        times = []
        dummy = torch.empty(ALLOC_SIZE // 4, device=DEVICE)
        torch.npu.synchronize()
        streams = [torch.npu.Stream() for _ in range(8)]
        for i in range(iter):
            t0 = time.perf_counter_ns()
            # pinned memory allocation
            buf = torch.empty(
                ALLOC_SIZE // 4,
                dtype=torch.float32,
                pin_memory=True
            )

            with torch.npu.stream(streams[i % len(streams)]):
                # dummy computation
               dummy.copy_(buf, non_blocking=True)
            t1 = time.perf_counter_ns()
            times.append((t1 - t0) / 1e3) # us
        torch.npu.synchronize()
        return times


    @parametrize("use_background_threads", ["True", "False"])
    def test_pinned_memory_background_threads(self, use_background_threads):
        self.copy_tensor() # warm up
        torch.npu.memory._set_allocator_settings(f"pinned_use_background_threads:{use_background_threads}")
        times = self.copy_tensor(ITERS)
        print(f"pinned_use_background_threads:{use_background_threads}")
        print(f"avg: {statistics.mean(times)} us\np80: {statistics.quantiles(times, n=20)[16]} us\n")

instantiate_parametrized_tests(TestPinnedMemoryBackgroundThreads)

if __name__ == '__main__':
    run_tests() 