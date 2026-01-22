import torch
from torch.testing._internal.common_utils import run_tests, parametrize, instantiate_parametrized_tests
from testutils import TestUtils
from torch_npu._inductor.config import inductor_indirect_memory_mode
from torch_npu._inductor.npu_triton_heuristics import do_bench_using_profiling_npu

torch._inductor.config.force_disable_caches = True
torch._dynamo.config.recompile_limit = 4096

# table_shape, index_shape
IndexParamInfo = [
    # 1D
    [(10001, ), (128, ), torch.float32, torch.int64],
    [(2048, ), (32, ), torch.float32, torch.int64],
    # 2D
    [(101, 67), (13, ), torch.float32, torch.int64],
    [(512, 4096), (16, ), torch.float32, torch.int64],
    # 3D
    [(100000, 64, 32), (128, ), torch.float32, torch.int64],
    [(5000, 128, 10), (8, ), torch.float32, torch.int64],
    # 4D
    [(100, 100, 100, 100), (8, ), torch.float32, torch.int64],
]

IndexSelectParamInfoBenchmark = [
    # 1D
    [(2048, ), (32, ), torch.float32, torch.int64],
    [(2048, ), (64, ), torch.float32, torch.int64],
    [(2048, ), (128, ), torch.float32, torch.int64],
    [(2048, ), (256, ), torch.float32, torch.int64],
    [(2048, ), (2048, ), torch.float32, torch.int64],

    # 2D
    [(128, 2), (100, ), torch.float32, torch.int64],
    [(2, 1024), (100, ), torch.float32, torch.int64],
    [(2, 1024), (16, ), torch.float32, torch.int64],
    [(5000, 64), (16, ), torch.float32, torch.int64],
    [(5000, 64), (16, ), torch.float32, torch.int64],

    # 3D
    [(128, 2, 2), (128, ), torch.float32, torch.int64],
    [(2, 128, 2), (128, ), torch.float32, torch.int64],
    [(2, 2, 1024), (128, ), torch.float32, torch.int64],
    [(2, 1, 1024), (128, ), torch.float32, torch.int64],
    [(2, 1, 1024), (64, ), torch.float32, torch.int64],

    # 4D
    [(128, 2, 2, 2), (128, ), torch.float32, torch.int64],
    [(2, 128, 2, 2), (128, ), torch.float32, torch.int64],
    [(2, 2, 128, 2), (128, ), torch.float32, torch.int64],
    [(16, 3, 244, 244), (4, ), torch.float32, torch.int64],
    [(64, 128, 14, 14), (64, ), torch.float32, torch.int64],
]


class TestAtenIndexSimt(TestUtils):
    def index(self, table, index):
        return torch.ops.aten.index(table, index)

    @parametrize('para_info', IndexParamInfo)
    def test_aten_index(self, para_info, enable_profiling=False):
        [table_shape, indice_shape, table_dtype, indice_dtype] = para_info
        indices = []
        for bound in table_shape:
            indice = torch.randint(0, bound, size=indice_shape, dtype=indice_dtype, device='npu')
            indices.append(indice)
        table = torch.randn(table_shape, requires_grad=False, dtype=table_dtype, device='npu')

        index_triton = torch.compile(self.index, backend="inductor", dynamic=False)

        def eager_fn():
            return self.index(table, indices)
        
        def inductor_fn():
            return index_triton(table, indices)

        r = eager_fn()
        r1 = inductor_fn()
        self.assertEqual(r, r1)

        if enable_profiling:
            eager_time = do_bench_using_profiling_npu(eager_fn)
            inductor_time = do_bench_using_profiling_npu(inductor_fn)
            self.write_performance_info("TestAtenIndexSimt_perf.csv", {
                "op type": "aten.index",
                "shape": f"{table_shape}, {indice_shape}",
                "dtype": f"{table_dtype}, {indice_dtype}",
                "eager_time": f"{eager_time:.2f}",
                "inductor_time": f"{inductor_time:.2f}"
            })

instantiate_parametrized_tests(TestAtenIndexSimt)

if __name__ == "__main__":
    if inductor_indirect_memory_mode:
        run_tests()
