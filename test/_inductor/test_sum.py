import torch
import torch_npu
import torch_npu._inductor

import pytest
from testutils import OperatorType, TestUtils


class TestSum(TestUtils):
    __TIME_LIMIT = 100
    __OPTYPE = OperatorType.REDUCTION

    def op_calc(self, input_element, dim):
        return torch.sum(input_element, dim)
    # 规约轴和非规约轴对齐用例 float32 XBLOCK_SUB>=8:shape=(8,32)
    # non-persistent reduction 用例 规约轴>1024:shape=(8,8,8,2048) dim=-1
    _reduction_extest_shape4d_all = [(8, 32), (8, 8, 8, 2048)]
    _reduction_extest_dim4d_low = [-1]
    _reduction_extest_dim4d_all = [0, 1, 2]

    # 在连续测试场景下，测试结果不稳定，建议单独重测批量测试未通过的case
    # 若需测试更多数据类型，将dtype手动修改，若在一个ut中涉及多个dtype的更改，可能因为tiling固化导致失败
    # 对indexing开关情况的测试需要用外部参数--npu-indexing=True/False完成
    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape', _reduction_extest_shape4d_all)
    @pytest.mark.parametrize('dim', _reduction_extest_dim4d_low)
    @pytest.mark.parametrize('dtype', ['float32'])
    def test_reduction_cases_shapes(self, shape, dim, dtype, clear_cache):
        print(f"shape={shape}")
        print(f"dim={dim}")
        print(f"dtype={dtype}")
        print('npu_indexing={}'.format(torch_npu._inductor.config.enable_npu_indexing))

        input_element = self._generate_tensor(shape, dtype)
        std_sum = self.op_calc(input_element, dim)
        compiled_op_calc = torch.compile(self.op_calc, backend="inductor", dynamic=False)
        inductor_sum_tmp = compiled_op_calc(input_element, dim)
        if dtype == 'int32' or dtype == 'int64':
            # inductor return float32,need to change int64 for assert
            inductor_sum = inductor_sum_tmp.long()
        elif dtype == 'float16':
            # inductor return float32,need to change float16 for assert
            inductor_sum = inductor_sum_tmp.half()
        elif dtype == 'bfloat16':
            # inductor return float32,need to change float32 for assert
            std_sum = std_sum.float()
            inductor_sum = inductor_sum_tmp
        else:
            inductor_sum = inductor_sum_tmp

        # print(f"std_sum={std_sum[0:8]}")
        # print(f"inductor_sum={inductor_sum[0:8]}")
        torch.testing.assert_close(std_sum, inductor_sum, rtol=1e-1, atol=1e-1)

    @pytest.mark.timeout(__TIME_LIMIT)
    @pytest.mark.parametrize('shape', [(32, 16, 64, 128)])
    @pytest.mark.parametrize('dim', _reduction_extest_dim4d_all)
    @pytest.mark.parametrize('dtype', ['float32'])
    def test_reduction_cases_dims(self, shape, dim, dtype, clear_cache):
        print(f"shape= {shape}")
        print(f"dim= {dim}")
        print(f"dtype= {dtype}")
        print('npu_indexing= {}'.format(torch_npu._inductor.config.enable_npu_indexing))

        input_element = self._generate_tensor(shape, dtype)
        std_sum = self.op_calc(input_element, dim)
        compiled_op_calc = torch.compile(self.op_calc, backend="inductor", dynamic=False)
        inductor_sum = compiled_op_calc(input_element, dim)

        torch.testing.assert_close(std_sum, inductor_sum, rtol=1e-1, atol=1e-1)

if __name__ == "__main__":
    size = (32, 16, 64, 128)
    test = TestSum()
    test.test_reduction_cases_shapes(size, 2, 'float32', None)
