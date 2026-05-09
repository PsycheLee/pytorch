import ctypes
import inspect
from pathlib import Path
import torch
import torch_npu
from torch_npu.testing.testcase import TestCase, run_tests

try:
    import torch_test_cpp_extension.npu as npu_extension
except ImportError as e:
    raise RuntimeError("test_cpp_extensions_aot.py cannot be invoked directly.") from e

class TestStableLibtorch(TestCase):
    @classmethod
    def setUpClass(cls):
        so_files = list(Path(inspect.getfile(npu_extension)).parent.glob("*libtorch*"))
        with torch._ops.dl_open_guard():
            loaded_lib = ctypes.CDLL(str(so_files[0]))

    def test_my__adaptive_avg_pool2d(self):
        self_ = torch.randn(1, 3, 6, 6).npu()
        output_size = [3, 3]
        res = torch.ops.libtorch_agn_211.my__adaptive_avg_pool2d(self_, output_size)
        # TODO: add assertion
    def test_my__adaptive_avg_pool2d_backward(self):
        grad_output = torch.randn(1, 3, 3, 3).npu()
        self_ = torch.randn(1, 3, 6, 6).npu()
        res = torch.ops.libtorch_agn_211.my__adaptive_avg_pool2d_backward(grad_output, self_)
        # TODO: add assertion
    def test_my__adaptive_avg_pool3d(self):
        self_ = torch.randn(1, 3, 6, 6, 6).npu()
        output_size = [3, 3, 3]
        res = torch.ops.libtorch_agn_211.my__adaptive_avg_pool3d(self_, output_size)
        # TODO: add assertion
    def test_my__adaptive_avg_pool3d_backward(self):
        grad_output = torch.randn(1, 3, 3, 3, 3).npu()
        self_ = torch.randn(1, 3, 6, 6, 6).npu()
        res = torch.ops.libtorch_agn_211.my__adaptive_avg_pool3d_backward(grad_output, self_)
        # TODO: add assertion
    def test_my__cdist_backward(self):
        grad = torch.randn(2, 3, 4).npu()
        x1 = torch.randn(2, 3, 5).npu()
        x2 = torch.randn(2, 4, 5).npu()
        p = 2.0
        cdist = torch.randn(2, 3, 4).npu()
        res = torch.ops.libtorch_agn_211.my__cdist_backward(grad, x1, x2, p, cdist)
        # TODO: add assertion
    def test_my__cdist_forward(self):
        x1 = torch.randn(2, 3, 5).npu()
        x2 = torch.randn(2, 4, 5).npu()
        p = 2.0
        compute_mode = None
        res = torch.ops.libtorch_agn_211.my__cdist_forward(x1, x2, p, compute_mode)
        # TODO: add assertion
    def notest_my__embedding_bag(self):
        weight = torch.randn(10, 3).npu()
        indices = torch.tensor([1, 2, 4, 5, 4, 3, 2, 9], dtype=torch.long).npu()
        offsets = torch.tensor([0, 4], dtype=torch.long).npu()
        scale_grad_by_freq = False
        mode = 0
        sparse = False
        per_sample_weights = torch.ones(8).npu()
        include_last_offset = False
        padding_idx = -1
        res = torch.ops.libtorch_agn_211.my__embedding_bag(weight, indices, offsets, scale_grad_by_freq, mode, sparse, per_sample_weights, include_last_offset, padding_idx)
        # TODO: add assertion
    def notest_my__embedding_bag_forward_only(self):
        weight = torch.randn(10, 3).npu()
        indices = torch.tensor([1, 2, 4, 5, 4, 3, 2, 9], dtype=torch.long).npu()
        offsets = torch.tensor([0, 4], dtype=torch.long).npu()
        scale_grad_by_freq = False
        mode = 0
        sparse = False
        per_sample_weights = torch.ones(8).npu()
        include_last_offset = False
        padding_idx = -1
        res = torch.ops.libtorch_agn_211.my__embedding_bag_forward_only(weight, indices, offsets, scale_grad_by_freq, mode, sparse, per_sample_weights, include_last_offset, padding_idx)
        # TODO: add assertion
    def notest_my__embedding_bag_per_sample_weights_backward(self):
        grad = torch.randn(2, 3).npu()
        weight = torch.randn(10, 3).npu()
        indices = torch.tensor([1, 2, 4, 5], dtype=torch.long).npu()
        offsets = torch.tensor([0, 2], dtype=torch.long).npu()
        offset2bag = torch.tensor([0, 0, 1, 1], dtype=torch.long).npu()
        mode = 0
        padding_idx = -1
        res = torch.ops.libtorch_agn_211.my__embedding_bag_per_sample_weights_backward(grad, weight, indices, offsets, offset2bag, mode, padding_idx)
        # TODO: add assertion
    def notest_my__fft_c2c(self):
        self_ = torch.randn(4, 4, dtype=torch.complex64).npu()
        dim = [-1]
        normalization = 0
        forward = True
        res = torch.ops.libtorch_agn_211.my__fft_c2c(self_, dim, normalization, forward)
        # TODO: add assertion
    def notest_my__fft_r2c(self):
        self_ = torch.randn(4, 4).npu()
        dim = [-1]
        normalization = 0
        onesided = True
        res = torch.ops.libtorch_agn_211.my__fft_r2c(self_, dim, normalization, onesided)
        # TODO: add assertion
    def notest_my__fused_moving_avg_obs_fq_helper_functional(self):
        self_ = torch.randn(4, 4).npu()
        observer_on = torch.tensor(1.0).npu()
        fake_quant_on = torch.tensor(1.0).npu()
        running_min = torch.tensor(0.0).npu()
        running_max = torch.tensor(1.0).npu()
        scale = torch.tensor(0.1).npu()
        zero_point = torch.tensor(0).npu()
        averaging_const = 0.01
        quant_min = 0
        quant_max = 255
        ch_axis = -1
        per_row_fake_quant = False
        symmetric_quant = False
        res = torch.ops.libtorch_agn_211.my__fused_moving_avg_obs_fq_helper_functional(self_, observer_on, fake_quant_on, running_min, running_max, scale, zero_point, averaging_const, quant_min, quant_max, ch_axis, per_row_fake_quant, symmetric_quant)
        # TODO: add assertion
    def notest_my__fused_rms_norm(self):
        input = torch.randn(2, 3, 4).npu()
        normalized_shape = [3, 4]
        weight = torch.ones(3, 4).npu()
        eps = 1e-5
        res = torch.ops.libtorch_agn_211.my__fused_rms_norm(input, normalized_shape, weight, eps)
        # TODO: add assertion
    def test_my__pdist_forward(self):
        self_ = torch.randn(4, 3).npu()
        p = 2.0
        res = torch.ops.libtorch_agn_211.my__pdist_forward(self_, p)
        # TODO: add assertion
    def notest_my__scaled_dot_product_fused_attention_overrideable(self):
        query = torch.randn(2, 4, 8, 16).npu()
        key = torch.randn(2, 4, 8, 16).npu()
        value = torch.randn(2, 4, 8, 16).npu()
        attn_bias = None
        dropout_p = 0.0
        is_causal = False
        return_debug_mask = False
        scale = None
        res = torch.ops.libtorch_agn_211.my__scaled_dot_product_fused_attention_overrideable(query, key, value, attn_bias, dropout_p, is_causal, return_debug_mask, scale)
        # TODO: add assertion
    def notest_my__scaled_dot_product_fused_attention_overrideable_backward(self):
        grad_out = torch.randn(2, 4, 8, 16).npu()
        query = torch.randn(2, 4, 8, 16).npu()
        key = torch.randn(2, 4, 8, 16).npu()
        value = torch.randn(2, 4, 8, 16).npu()
        attn_bias = torch.zeros(2, 4, 8, 8).npu()
        grad_input_mask = [True, True, True]
        out = torch.randn(2, 4, 8, 16).npu()
        logsumexp = torch.randn(2, 4, 8).npu()
        cum_seq_q = torch.zeros(1, dtype=torch.int32).npu()
        cum_seq_k = torch.zeros(1, dtype=torch.int32).npu()
        max_q = 8
        max_k = 8
        dropout_p = 0.0
        is_causal = False
        philox_seed = torch.tensor(0, dtype=torch.int64).npu()
        philox_offset = torch.tensor(0, dtype=torch.int64).npu()
        scale = None
        res = torch.ops.libtorch_agn_211.my__scaled_dot_product_fused_attention_overrideable_backward(grad_out, query, key, value, attn_bias, grad_input_mask, out, logsumexp, cum_seq_q, cum_seq_k, max_q, max_k, dropout_p, is_causal, philox_seed, philox_offset, scale)
        # TODO: add assertion
    def notest_my__thnn_fused_lstm_cell(self):
        input_gates = torch.randn(4, 12).npu()
        hidden_gates = torch.randn(4, 12).npu()
        cx = torch.randn(4, 3).npu()
        input_bias = None
        hidden_bias = None
        res = torch.ops.libtorch_agn_211.my__thnn_fused_lstm_cell(input_gates, hidden_gates, cx, input_bias, hidden_bias)
        # TODO: add assertion
    def notest_my__trilinear(self): # input 
        i1 = torch.randn(3, 4).npu()
        i2 = torch.randn(4, 5).npu()
        i3 = torch.randn(5, 3).npu()
        expand1 = [3, 4, 5]
        expand2 = [3, 4, 5]
        expand3 = [3, 4, 5]
        sumdim = [0, 2]
        unroll_dim = 1
        res = torch.ops.libtorch_agn_211.my__trilinear(i1, i2, i3, expand1, expand2, expand3, sumdim, unroll_dim)
        # TODO: add assertion
    def test_my_abs(self):
        self_ = torch.randn(2, 3).npu()
        res = torch.ops.libtorch_agn_211.my_abs(self_)
        # TODO: add assertion
    def test_my_adaptive_max_pool2d(self):
        self_ = torch.randn(1, 3, 6, 6).npu()
        output_size = [3, 3]
        res = torch.ops.libtorch_agn_211.my_adaptive_max_pool2d(self_, output_size)
        # TODO: add assertion
    def test_my_adaptive_max_pool2d_backward(self):
        grad_output = torch.randn(1, 3, 3, 3).npu()
        self_ = torch.randn(1, 3, 6, 6).npu()
        indices = torch.zeros(1, 3, 3, 3, dtype=torch.long).npu()
        res = torch.ops.libtorch_agn_211.my_adaptive_max_pool2d_backward(grad_output, self_, indices)
        # TODO: add assertion
    def test_my_adaptive_max_pool3d(self):
        self_ = torch.randn(1, 3, 6, 6, 6).npu()
        output_size = [3, 3, 3]
        res = torch.ops.libtorch_agn_211.my_adaptive_max_pool3d(self_, output_size)
        # TODO: add assertion
    def test_my_adaptive_max_pool3d_backward(self):
        grad_output = torch.randn(1, 3, 3, 3, 3).npu()
        self_ = torch.randn(1, 3, 6, 6, 6).npu()
        indices = torch.zeros(1, 3, 3, 3, 3, dtype=torch.int32).npu()
        res = torch.ops.libtorch_agn_211.my_adaptive_max_pool3d_backward(grad_output, self_, indices)
        # TODO: add assertion
    def test_my_add_Scalar(self):
        self_ = torch.randn(2, 3).npu()
        other = 1.0
        alpha = 1.0
        res = torch.ops.libtorch_agn_211.my_add_Scalar(self_, other, alpha)
        # TODO: add assertion
    def test_my_add_Tensor(self):
        self_ = torch.randn(2, 3).npu()
        other = torch.randn(2, 3).npu()
        alpha = 1.0
        res = torch.ops.libtorch_agn_211.my_add_Tensor(self_, other, alpha)
        # TODO: add assertion
    def test_my_addbmm(self):
        self_ = torch.randn(2, 3).npu()
        batch1 = torch.randn(4, 2, 5).npu()
        batch2 = torch.randn(4, 5, 3).npu()
        beta = 1.0
        alpha = 1.0
        res = torch.ops.libtorch_agn_211.my_addbmm(self_, batch1, batch2, beta, alpha)
        # TODO: add assertion
    def test_my_addmm_out(self):
        out = torch.randn(2, 3).npu()
        self_ = torch.randn(2, 3).npu()
        mat1 = torch.randn(2, 4).npu()
        mat2 = torch.randn(4, 3).npu()
        beta = 1.0
        alpha = 1.0
        res = torch.ops.libtorch_agn_211.my_addmm_out(out, self_, mat1, mat2, beta, alpha)
        # TODO: add assertion
    def test_my_addmv(self):
        self_ = torch.randn(2).npu()
        mat = torch.randn(2, 3).npu()
        vec = torch.randn(3).npu()
        beta = 1.0
        alpha = 1.0
        res = torch.ops.libtorch_agn_211.my_addmv(self_, mat, vec, beta, alpha)
        # TODO: add assertion
    def test_my_angle(self):
        self_ = torch.randn(2, 3, dtype=torch.complex64).npu()
        res = torch.ops.libtorch_agn_211.my_angle(self_)
        # TODO: add assertion
    def test_my_avg_pool2d(self):
        self_ = torch.randn(1, 3, 6, 6).npu()
        kernel_size = [3, 3]
        stride = [3, 3]
        padding = [0, 0]
        ceil_mode = False
        count_include_pad = True
        divisor_override = None
        res = torch.ops.libtorch_agn_211.my_avg_pool2d(self_, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override)
        # TODO: add assertion
    def test_my_avg_pool2d_backward(self):
        grad_output = torch.randn(1, 3, 2, 2).npu()
        self_ = torch.randn(1, 3, 6, 6).npu()
        kernel_size = [3, 3]
        stride = [3, 3]
        padding = [0, 0]
        ceil_mode = False
        count_include_pad = True
        divisor_override = None
        res = torch.ops.libtorch_agn_211.my_avg_pool2d_backward(grad_output, self_, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override)
        # TODO: add assertion
    def test_my_avg_pool3d(self):
        self_ = torch.randn(1, 3, 6, 6, 6).npu()
        kernel_size = [3, 3, 3]
        stride = [3, 3, 3]
        padding = [0, 0, 0]
        ceil_mode = False
        count_include_pad = True
        divisor_override = None
        res = torch.ops.libtorch_agn_211.my_avg_pool3d(self_, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override)
        # TODO: add assertion
    def test_my_avg_pool3d_backward(self):
        grad_output = torch.randn(1, 3, 2, 2, 2).npu()
        self_ = torch.randn(1, 3, 6, 6, 6).npu()
        kernel_size = [3, 3, 3]
        stride = [3, 3, 3]
        padding = [0, 0, 0]
        ceil_mode = False
        count_include_pad = True
        divisor_override = None
        res = torch.ops.libtorch_agn_211.my_avg_pool3d_backward(grad_output, self_, kernel_size, stride, padding, ceil_mode, count_include_pad, divisor_override)
        # TODO: add assertion
    def test_my_baddbmm_out(self):
        out = torch.randn(4, 2, 3).npu()
        self_ = torch.randn(4, 2, 3).npu()
        batch1 = torch.randn(4, 2, 5).npu()
        batch2 = torch.randn(4, 5, 3).npu()
        beta = 1.0
        alpha = 1.0
        res = torch.ops.libtorch_agn_211.my_baddbmm_out(out, self_, batch1, batch2, beta, alpha)
        # TODO: add assertion
    def test_my_bernoulli__Tensor(self):
        self_ = torch.rand(2, 3).npu()
        p = torch.rand(2, 3).npu()
        generator = None
        #generator = torch.Generator(device="npu").manual_seed(12345)
        res = torch.ops.libtorch_agn_211.my_bernoulli__Tensor(self_, p, generator)
        # TODO: add assertion
    def test_my_bernoulli__float(self):
        self_ = torch.rand(2, 3).npu()
        p = 0.5
        generator = None
        #generator = torch.Generator(device="npu").manual_seed(12345)
        res = torch.ops.libtorch_agn_211.my_bernoulli__float(self_, p, generator)
        # TODO: add assertion
    def test_my_bmm_out(self):
        out = torch.randn(4, 2, 3).npu()
        self_ = torch.randn(4, 2, 5).npu()
        mat2 = torch.randn(4, 5, 3).npu()
        res = torch.ops.libtorch_agn_211.my_bmm_out(out, self_, mat2)
        # TODO: add assertion
    def test_my_bucketize_Tensor(self):
        self_ = torch.tensor([1, 3, 5, 7, 9]).npu()
        boundaries = torch.tensor([2, 4, 6, 8]).npu()
        out_int32 = False
        right = False
        res = torch.ops.libtorch_agn_211.my_bucketize_Tensor(self_, boundaries, out_int32, right)
        # TODO: add assertion
    def test_my_cat(self):
        tensors = [torch.randn(2, 3).npu(), torch.randn(2, 3).npu()]
        dim = 0
        res = torch.ops.libtorch_agn_211.my_cat(tensors, dim)
        # TODO: add assertion
    def test_my_cholesky_solve(self):
        self_ = torch.randn(3, 3).npu()
        input2 = torch.randn(3, 3).triu().npu()
        upper = True
        res = torch.ops.libtorch_agn_211.my_cholesky_solve(self_, input2, upper)
        # TODO: add assertion
    def notest_my_convolution(self):
        input = torch.randn(1, 3, 4).npu()
        weight = torch.randn(3, 3, 3).npu()
        bias = torch.randn(3).npu()
        stride = [1]
        padding = [0]
        dilation = [1]
        transposed = False
        output_padding = [0]
        groups = 1
        res = torch.ops.libtorch_agn_211.my_convolution(input, weight, bias, stride, padding, dilation, transposed, output_padding, groups)
        # TODO: add assertion
    def notest_my_convolution_backward(self):
        grad_output = torch.randn(1, 3, 2).npu()
        input = torch.randn(1, 3, 4).npu()
        weight = torch.randn(3, 3, 3).npu()
        bias_sizes = [[], []]
        stride = [1]
        padding = [0]
        dilation = [1]
        transposed = False
        output_padding = [0]
        groups = 1
        output_mask = [True, True, True]
        res = torch.ops.libtorch_agn_211.my_convolution_backward(grad_output, input, weight, bias_sizes, stride, padding, dilation, transposed, output_padding, groups, output_mask)
        # TODO: add assertion
    def test_my_cummax(self):
        self_ = torch.randn(2, 3).npu()
        dim = 1
        res = torch.ops.libtorch_agn_211.my_cummax(self_, dim)
        # TODO: add assertion
    def test_my_cummin(self):
        self_ = torch.randn(2, 3).npu()
        dim = 1
        res = torch.ops.libtorch_agn_211.my_cummin(self_, dim)
        # TODO: add assertion
    def test_my_cumsum(self):
        self_ = torch.randn(2, 3).npu()
        dim = 1
        dtype = None
        res = torch.ops.libtorch_agn_211.my_cumsum(self_, dim, dtype)
        # TODO: add assertion
    def test_my_exponential(self):
        self_ = torch.rand(2, 3).npu()
        lambd = 1.0
        generator = None
        #generator = torch.Generator(device="npu").manual_seed(12345)
        res = torch.ops.libtorch_agn_211.my_exponential(self_, lambd, generator)
        # TODO: add assertion
    def test_my_fill__Scalar(self):
        self_ = torch.randn(2, 3).npu()
        value = 1.0
        res = torch.ops.libtorch_agn_211.my_fill__Scalar(self_, value)
        # TODO: add assertion
    def test_my_grid_sampler_2d_backward(self):
        grad_output = torch.randn(1, 1, 2, 2).npu()
        input = torch.randn(1, 1, 3, 3).npu()
        grid = torch.randn(1, 2, 2, 2).npu()
        interpolation_mode = 0
        padding_mode = 0
        align_corners = True
        output_mask = [True, True]
        res = torch.ops.libtorch_agn_211.my_grid_sampler_2d_backward(grad_output, input, grid, interpolation_mode, padding_mode, align_corners, output_mask)
        # TODO: add assertion
    def test_my_hann_window(self):
        window_length = 5
        dtype = None
        layout = None
        device = None
        pin_memory = None
        res = torch.ops.libtorch_agn_211.my_hann_window(window_length, dtype, layout, device, pin_memory)
        # TODO: add assertion
    def test_my_histc(self):
        self_ = torch.randn(10).npu()
        bins = 5
        min = 0.0
        max = 1.0
        res = torch.ops.libtorch_agn_211.my_histc(self_, bins, min, max)
        # TODO: add assertion
    def test_my_index_Tensor(self):
        self_ = torch.randn(3, 4, 5).npu()
        indices = [torch.tensor([0, 2]).npu()]
        res = torch.ops.libtorch_agn_211.my_index_Tensor(self_, indices)
        # TODO: add assertion
    def test_my_index_put(self):
        self_ = torch.randn(3, 4).npu()
        indices = [torch.tensor([0, 2]).npu()]
        values = torch.randn(2, 4).npu()
        accumulate = False
        res = torch.ops.libtorch_agn_211.my_index_put(self_, indices, values, accumulate)
        # TODO: add assertion
    def test_my_kthvalue(self):
        self_ = torch.randn(3, 5).npu()
        k = 2
        dim = 1
        keepdim = False
        res = torch.ops.libtorch_agn_211.my_kthvalue(self_, k, dim, keepdim)
        # TODO: add assertion
    def test_my_logcumsumexp(self):
        self_ = torch.randn(2, 3).npu()
        dim = 1
        res = torch.ops.libtorch_agn_211.my_logcumsumexp(self_, dim)
        # TODO: add assertion
    def test_my_masked_scatter(self):
        self_ = torch.randn(2, 3).npu()
        mask = torch.tensor([[True, False, True], [False, True, False]]).npu()
        source = torch.randn(3).npu()
        res = torch.ops.libtorch_agn_211.my_masked_scatter(self_, mask, source)
        # TODO: add assertion
    def test_my_masked_scatter_backward(self):
        grad_output = torch.randn(2, 3).npu()
        mask = torch.tensor([[True, False, True], [False, True, False]]).npu()
        sizes = [2, 3]
        res = torch.ops.libtorch_agn_211.my_masked_scatter_backward(grad_output, mask, sizes)
        # TODO: add assertion
    def test_my_masked_select(self):
        self_ = torch.randn(2, 3).npu()
        mask = torch.tensor([[True, False, True], [False, True, False]]).npu()
        res = torch.ops.libtorch_agn_211.my_masked_select(self_, mask)
        # TODO: add assertion
    def test_my_max_pool2d_with_indices(self):
        self_ = torch.randn(1, 3, 6, 6).npu()
        kernel_size = [3, 3]
        stride = [3, 3]
        padding = [0, 0]
        dilation = [1, 1]
        ceil_mode = False
        res = torch.ops.libtorch_agn_211.my_max_pool2d_with_indices(self_, kernel_size, stride, padding, dilation, ceil_mode)
        # TODO: add assertion
    def test_my_max_pool2d_with_indices_backward(self):
        grad_output = torch.randn(1, 3, 2, 2).npu()
        self_ = torch.randn(1, 3, 6, 6).npu()
        kernel_size = [3, 3]
        stride = [3, 3]
        padding = [0, 0]
        dilation = [1, 1]
        ceil_mode = False
        indices = torch.zeros(1, 3, 2, 2, dtype=torch.int8).npu()
        res = torch.ops.libtorch_agn_211.my_max_pool2d_with_indices_backward(grad_output, self_, kernel_size, stride, padding, dilation, ceil_mode, indices)
        # TODO: add assertion
    def test_my_max_pool3d_with_indices(self):
        self_ = torch.randn(1, 3, 6, 6, 6).npu()
        kernel_size = [3, 3, 3]
        stride = [3, 3, 3]
        padding = [0, 0, 0]
        dilation = [1, 1, 1]
        ceil_mode = False
        res = torch.ops.libtorch_agn_211.my_max_pool3d_with_indices(self_, kernel_size, stride, padding, dilation, ceil_mode)
        # TODO: add assertion
    def test_my_max_pool3d_with_indices_backward(self):
        grad_output = torch.randn(1, 3, 2, 2, 2).npu()
        self_ = torch.randn(1, 3, 6, 6, 6).npu()
        kernel_size = [3, 3, 3]
        stride = [3, 3, 3]
        padding = [0, 0, 0]
        dilation = [1, 1, 1]
        ceil_mode = False
        indices = torch.zeros(1, 3, 2, 2, 2, dtype=torch.int32).npu()
        res = torch.ops.libtorch_agn_211.my_max_pool3d_with_indices_backward(grad_output, self_, kernel_size, stride, padding, dilation, ceil_mode, indices)
        # TODO: add assertion
    def test_my_max_unpool2d(self):
        self_ = torch.randn(1, 3, 2, 2).npu()
        indices = torch.zeros(1, 3, 2, 2, dtype=torch.long).npu()
        output_size = [6, 6]
        res = torch.ops.libtorch_agn_211.my_max_unpool2d(self_, indices, output_size)
        # TODO: add assertion
    def test_my_max_unpool3d(self):
        self_ = torch.randn(1, 3, 2, 2, 2).npu()
        indices = torch.zeros(1, 3, 2, 2, 2, dtype=torch.long).npu()
        output_size = [6, 6, 6]
        stride = [3, 3, 3]
        padding = [0, 0, 0]
        res = torch.ops.libtorch_agn_211.my_max_unpool3d(self_, indices, output_size, stride, padding)
        # TODO: add assertion
    def test_my_median(self):
        self_ = torch.randn(2, 3).npu()
        res = torch.ops.libtorch_agn_211.my_median(self_)
        # TODO: add assertion
    def test_my_mm_dtype_out(self):
        out = torch.randn(2, 3).npu()
        self_ = torch.randn(2, 4).npu()
        mat2 = torch.randn(4, 3).npu()
        out_dtype = 6
        res = torch.ops.libtorch_agn_211.my_mm_dtype_out(out, self_, mat2, out_dtype)
        # TODO: add assertion
    def test_my_mm_out(self):
        out = torch.randn(2, 3).npu()
        self_ = torch.randn(2, 4).npu()
        mat2 = torch.randn(4, 3).npu()
        res = torch.ops.libtorch_agn_211.my_mm_out(out, self_, mat2)
        # TODO: add assertion
    def test_my_mul_Scalar(self):
        self_ = torch.randn(2, 3).npu()
        other = 2.0
        res = torch.ops.libtorch_agn_211.my_mul_Scalar(self_, other)
        # TODO: add assertion
    def test_my_mul_Tensor(self):
        self_ = torch.randn(2, 3).npu()
        other = torch.randn(2, 3).npu()
        res = torch.ops.libtorch_agn_211.my_mul_Tensor(self_, other)
        # TODO: add assertion
    def test_my_nanmedian(self):
        self_ = torch.randn(2, 3).npu()
        res = torch.ops.libtorch_agn_211.my_nanmedian(self_)
        # TODO: add assertion
    def test_my_narrow(self):
        self_ = torch.randn(3, 4).npu()
        dim = 0
        start = 1
        length = 2
        res = torch.ops.libtorch_agn_211.my_narrow(self_, dim, start, length)
        # TODO: add assertion
    def test_my_native_dropout(self):
        input = torch.randn(2, 3).npu()
        p = 0.5
        train = True
        res = torch.ops.libtorch_agn_211.my_native_dropout(input, p, train)
        # TODO: add assertion
    def test_my_nonzero(self):
        self_ = torch.tensor([[1, 0], [0, 1]]).to(torch.float32).npu()
        res = torch.ops.libtorch_agn_211.my_nonzero(self_)
        # TODO: add assertion
    def test_my_normal_functional(self):
        self_ = torch.randn(2, 3).npu()
        mean = 0.0
        std = 1.0
        generator = None
        #generator = torch.Generator(device="npu").manual_seed(12345)
        res = torch.ops.libtorch_agn_211.my_normal_functional(self_, mean, std, generator)
        # TODO: add assertion
    def test_my_pad(self):
        self_ = torch.randn(2, 3, 4).npu()
        pad = [1, 1]
        mode = 'constant'
        value = 0.0
        res = torch.ops.libtorch_agn_211.my_pad(self_, pad, mode, value)
        # TODO: add assertion
    def test_my_permute(self):
        self_ = torch.randn(2, 3, 4).npu()
        dims = [1, 2, 0]
        res = torch.ops.libtorch_agn_211.my_permute(self_, dims)
        # TODO: add assertion
    def test_my_polar(self):
        abs = torch.randn(2, 3).npu()
        angle = torch.randn(2, 3).npu()
        res = torch.ops.libtorch_agn_211.my_polar(abs, angle)
        # TODO: add assertion
    def test_my_pow_Scalar(self):
        self_ = 2.0
        exponent = torch.randn(2, 3).npu()
        res = torch.ops.libtorch_agn_211.my_pow_Scalar(self_, exponent)
        # TODO: add assertion
    def test_my_pow_Tensor_Scalar(self):
        self_ = torch.randn(2, 3).npu()
        exponent = 2.0
        res = torch.ops.libtorch_agn_211.my_pow_Tensor_Scalar(self_, exponent)
        # TODO: add assertion
    def test_my_pow_Tensor_Tensor(self):
        self_ = torch.randn(2, 3).npu()
        exponent = torch.randn(2, 3).npu()
        res = torch.ops.libtorch_agn_211.my_pow_Tensor_Tensor(self_, exponent)
        # TODO: add assertion
    def test_my_rand(self):
        size = [2, 3]
        dtype = None
        layout = None
        device = None
        pin_memory = None
        res = torch.ops.libtorch_agn_211.my_rand(size, dtype, layout, device, pin_memory)
        # TODO: add assertion
    def test_my_rand_generator(self):
        size = [2, 3]
        generator = None
        #generator = torch.Generator(device="npu").manual_seed(12345)
        dtype = None
        layout = None
        device = None
        pin_memory = None
        res = torch.ops.libtorch_agn_211.my_rand_generator(size, generator, dtype, layout, device, pin_memory)
        # TODO: add assertion
    def test_my_randint(self):
        high = 10
        size = [2, 3]
        dtype = None
        layout = None
        device = None
        pin_memory = None
        res = torch.ops.libtorch_agn_211.my_randint(high, size, dtype, layout, device, pin_memory)
        # TODO: add assertion
    def test_my_randint_generator(self):
        high = 10
        size = [2, 3]
        generator = None
        #generator = torch.Generator(device="npu").manual_seed(12345)
        dtype = None
        layout = None
        device = None
        pin_memory = None
        res = torch.ops.libtorch_agn_211.my_randint_generator(high, size, generator, dtype, layout, device, pin_memory)
        # TODO: add assertion
    def test_my_randint_low(self):
        low = 0
        high = 10
        size = [2, 3]
        dtype = None
        layout = None
        device = None
        pin_memory = None
        res = torch.ops.libtorch_agn_211.my_randint_low(low, high, size, dtype, layout, device, pin_memory)
        # TODO: add assertion
    def test_my_randint_low_out(self):
        out = torch.empty(2, 3, dtype=torch.long).npu()
        low = 0
        high = 10
        size = [2, 3]
        res = torch.ops.libtorch_agn_211.my_randint_low_out(out, low, high, size)
        # TODO: add assertion
    def test_my_randn(self):
        size = [2, 3]
        dtype = None
        layout = None
        device = None
        pin_memory = None
        res = torch.ops.libtorch_agn_211.my_randn(size, dtype, layout, device, pin_memory)
        # TODO: add assertion
    def test_my_randn_generator(self):
        size = [2, 3]
        generator = None
        #generator = torch.Generator(device="npu").manual_seed(12345)
        dtype = None
        layout = None
        device = None
        pin_memory = None
        res = torch.ops.libtorch_agn_211.my_randn_generator(size, generator, dtype, layout, device, pin_memory)
        # TODO: add assertion
    def test_my_randperm(self):
        n = 5
        dtype = None
        layout = None
        device = None
        pin_memory = None
        res = torch.ops.libtorch_agn_211.my_randperm(n, dtype, layout, device, pin_memory)
        # TODO: add assertion
    def test_my_replication_pad1d_backward(self):
        grad_output = torch.randn(1, 2, 5).npu()
        self_ = torch.randn(1, 2, 3).npu()
        padding = [1, 1]
        res = torch.ops.libtorch_agn_211.my_replication_pad1d_backward(grad_output, self_, padding)
        # TODO: add assertion
    def test_my_replication_pad2d_backward(self):
        grad_output = torch.randn(1, 2, 5, 5).npu()
        self_ = torch.randn(1, 2, 3, 3).npu()
        padding = [1, 1, 1, 1]
        res = torch.ops.libtorch_agn_211.my_replication_pad2d_backward(grad_output, self_, padding)
        # TODO: add assertion
    def test_my_reshape(self):
        self_ = torch.randn(2, 3, 4).npu()
        shape = [6, 4]
        res = torch.ops.libtorch_agn_211.my_reshape(self_, shape)
        # TODO: add assertion
    def test_my_resize_(self):
        self_ = torch.randn(2, 3).npu()
        size = [3, 4]
        memory_format = None
        res = torch.ops.libtorch_agn_211.my_resize_(self_, size, memory_format)
        # TODO: add assertion
    def test_my_resize_as_(self):
        self_ = torch.randn(2, 3).npu()
        the_template = torch.randn(3, 4).npu()
        memory_format = None
        res = torch.ops.libtorch_agn_211.my_resize_as_(self_, the_template, memory_format)
        # TODO: add assertion
    def test_my_scatter_src_out(self):
        out = torch.randn(2, 3).npu()
        self_ = torch.randn(2, 3).npu()
        dim = 1
        index = torch.randn(2, 3).npu().to(torch.int32)
        src = torch.randn(2, 3).npu()
        res = torch.ops.libtorch_agn_211.my_scatter_src_out(out, self_, dim, index, src)
        # TODO: add assertion
    def test_my_scatter_value_out(self):
        out = torch.randn(2, 3).npu()
        self_ = torch.randn(2, 3).npu()
        dim = 1
        index = torch.randn(2, 3).npu().to(torch.int32)
        value = 1.0
        res = torch.ops.libtorch_agn_211.my_scatter_value_out(out, self_, dim, index, value)
        # TODO: add assertion
    def notest_my_searchsorted_Scalar(self):
        sorted_sequence = torch.randn(2, 3).npu()
        self_ = 1.0
        out_int32 = False
        right = False
        side = None
        sorter = torch.randn(2, 3).npu()
        res = torch.ops.libtorch_agn_211.my_searchsorted_Scalar(sorted_sequence, self_, out_int32, right, side, sorter)
        # TODO: add assertion
    def notest_my_searchsorted_Tensor(self):
        sorted_sequence = torch.randn(2, 3).npu()
        self_ = torch.randn(2, 3).npu()
        out_int32 = False
        right = False
        side = None
        sorter = torch.randn(2, 3).npu()
        res = torch.ops.libtorch_agn_211.my_searchsorted_Tensor(sorted_sequence, self_, out_int32, right, side, sorter)
        # TODO: add assertion
    def test_my_set__source_Tensor(self):
        self_ = torch.randn(2, 3).npu()
        source = torch.randn(2, 3).npu()
        res = torch.ops.libtorch_agn_211.my_set__source_Tensor(self_, source)
        # TODO: add assertion
    def test_my_slice_Tensor(self):
        self_ = torch.randn(2, 3).npu()
        dim = 1
        start = None
        end = None
        step = 1
        res = torch.ops.libtorch_agn_211.my_slice_Tensor(self_, dim, start, end, step)
        # TODO: add assertion
    def test_my_soft_margin_loss_backward(self):
        grad_output = torch.randn(2, 3).npu()
        self_ = torch.randn(2, 3).npu()
        target = torch.randn(2, 3).npu()
        reduction = 1
        res = torch.ops.libtorch_agn_211.my_soft_margin_loss_backward(grad_output, self_, target, reduction)
        # TODO: add assertion
    def test_my_sort(self):
        self_ = torch.randn(2, 3).npu()
        dim = 1
        descending = False
        res = torch.ops.libtorch_agn_211.my_sort(self_, dim, descending)
        # TODO: add assertion
    def test_my_sort_stable(self):
        self_ = torch.randn(2, 3).npu()
        stable = None
        dim = 1
        descending = False
        res = torch.ops.libtorch_agn_211.my_sort_stable(self_, stable, dim, descending)
        # TODO: add assertion
    def test_my_squeeze_dim(self):
        self_ = torch.randn(2, 3).npu()
        dim = 1
        res = torch.ops.libtorch_agn_211.my_squeeze_dim(self_, dim)
        # TODO: add assertion
    def test_my_to_sparse(self):
        self_ = torch.randn(2, 3).npu()
        layout = None
        #blocksize = [[1], [1]]
        blocksize = None
        dense_dim = None
        res = torch.ops.libtorch_agn_211.my_to_sparse(self_, layout, blocksize, dense_dim)
        # TODO: add assertion
    def test_my_topk(self):
        self_ = torch.randn(3, 5).npu()
        k = 2
        dim = 1
        largest = True
        sorted = True
        res = torch.ops.libtorch_agn_211.my_topk(self_, k, dim, largest, sorted)
        # TODO: add assertion
    def test_my_uniform(self):
        self_ = torch.randn(2, 3).npu()
        from_ = 1.0
        to = 1.0
        generator = None
        #generator = torch.Generator(device="npu").manual_seed(12345)
        res = torch.ops.libtorch_agn_211.my_uniform(self_, from_, to, generator)
        # TODO: add assertion
    def test_my_upsample_bicubic2d_backward(self):
        grad_output = torch.randn(2, 3, 64, 64).npu()
        output_size = [64, 64]
        input_size = [2, 3, 32, 32]
        align_corners = False
        scales_h = None
        scales_w = None
        res = torch.ops.libtorch_agn_211.my_upsample_bicubic2d_backward(grad_output, output_size, input_size, align_corners, scales_h, scales_w)
        # TODO: add assertion
    def test_my_upsample_linear1d_backward(self):
        grad_output = torch.randn(1, 1, 3).npu()
        output_size = [3]
        input_size = [1, 1, 6]
        align_corners = False
        scales = None
        res = torch.ops.libtorch_agn_211.my_upsample_linear1d_backward(grad_output, output_size, input_size, align_corners, scales)
        # TODO: add assertion
    def test_my_upsample_trilinear3d_backward(self):
        grad_output = torch.randn(2, 2, 2, 2, 2).npu()
        output_size = [2, 2, 2]
        input_size = [2, 2, 1, 1, 1]
        align_corners = False
        scales_d = None
        scales_h = None
        scales_w = None
        res = torch.ops.libtorch_agn_211.my_upsample_trilinear3d_backward(grad_output, output_size, input_size, align_corners, scales_d, scales_h, scales_w)
        # TODO: add assertion
    def test_my_view_dtype(self):
        self_ = torch.randn(2, 3).npu()
        dtype = False
        res = torch.ops.libtorch_agn_211.my_view_dtype(self_, dtype)
        # TODO: add assertion
    def test_my_view_as_complex(self):
        self_ = torch.randn(2, 3, 2).npu()
        res = torch.ops.libtorch_agn_211.my_view_as_complex(self_)
        # TODO: add assertion
    def test_my_view_as_real(self):
        self_ = torch.randn(2, 3, dtype=torch.complex64).npu()
        res = torch.ops.libtorch_agn_211.my_view_as_real(self_)
        # TODO: add assertion

if __name__ == "__main__":
    run_tests()
