import gc
import torch
from torch.testing._internal.common_utils import run_tests, parametrize, instantiate_parametrized_tests
from testutils import TestUtils
from torch_npu._inductor.config import inductor_indirect_memory_mode
from torch_npu._inductor.npu_triton_heuristics import do_bench_using_profiling_npu

torch._inductor.config.force_disable_caches = True
torch._dynamo.config.recompile_limit = 4096

IndexSelectParamInfo = [
    # 1D
    [(10001, ), (128, ), (0, ), torch.float32, torch.int64],
    # 2D
    [(10001, 128), (128, ), (0, 1), torch.float32, torch.int64],
    # 3D
    [(10001, 128, 128), (128, ), (0, 1, 2), torch.float32, torch.int64],
    # 4D
    [(200, 128, 128, 64), (128, ), (0, 1, 2, 3), torch.float32, torch.int64],
]

IndexSelectParamInfoBenchmark = [
    # 1D
    [(10001, ), (32, ), (0, ), torch.float32, torch.int64],
    [(10001, ), (128, ), (0, ), torch.float32, torch.int64],
    [(10001, ), (1024, ), (0, ), torch.float32, torch.int64],

    # 2D
    [(9000, 128), (9000, ), (0, 1), torch.float32, torch.int64],
    [(9000, 128), (1024, ), (0, 1), torch.float32, torch.int64],
    [(10001, 32), (128, ), (0, 1), torch.float32, torch.int64],
    [(4, 128), (128, ), (0, 1), torch.float32, torch.int64],
    [(2048, 16), (20480, ), (0, 1), torch.float32, torch.int64],
    [(2048, 16), (1063, ), (0, 1), torch.float32, torch.int64],

    # 3D
    [(64, 32, 16), (1024, ), (0, 1, 2), torch.float32, torch.int64],
    [(64, 32, 16), (10000, ), (0, 1, 2), torch.float32, torch.int64],

    # 4D
    [(64, 32, 16, 8), (1024, ), (0, 1, 2, 3), torch.float32, torch.int64],
    [(64, 32, 16, 8), (10000, ), (0, 1, 2, 3), torch.float32, torch.int64],
]


class TestAtenIndexSelectSimt(TestUtils):
    def index_select(self, table, dim, indice):
        return torch.index_select(table, dim, indice)
    
    def do_single_test(self, dim, param_info):
        table_shape, index_shape, _, table_dtype, index_dtype = param_info
        indice = torch.randint(0, table_shape[dim], size=index_shape, dtype=index_dtype, device='npu')
        table = torch.randn(table_shape, requires_grad=False, dtype=table_dtype, device='npu')

        def eager_fn():
            return self.index_select(table, dim, indice)
        index_select_triton = torch.compile(self.index_select, backend="inductor", dynamic=False)

        r = eager_fn()
        r1 = index_select_triton()
        self.assertEqual(r, r1)

        if enable_profiling:
            eager_time = do_bench_using_profiling_npu(eager_fn)
            inductor_time = do_bench_using_profiling_npu(index_select_triton)
            self.write_performance_info("TestAtenIndexSelectSimt_perf.csv", {
                "op type": "aten.index_select",
                "dim": f"{dim}",
                "shape": f"{table_shape}, {index_shape}",
                "dtype": f"{table_dtype}, {index_dtype}",
                "eager_time": f"{eager_time:.2f}",
                "inductor_time": f"{inductor_time:.2f}"
            })
        gc.collect()

    @parametrize('param_info', IndexSelectParamInfo)
    def test_aten_index_select(self, param_info, enable_profiling=False):
        table_shape, index_shape, dims, table_dtype, index_dtype = param_info
        for dim in dims:
            self.do_single_test(dim, param_info)

instantiate_parametrized_tests(TestAtenIndexSelectSimt)

if __name__ == "__main__":
    if inductor_indirect_memory_mode:
        run_tests()