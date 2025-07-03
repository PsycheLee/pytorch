import torch
from torch.testing._internal.common_utils import run_tests
from testutils import TestUtils
import torch_npu


class TestAttnCp(TestUtils):
    shape = (8, 8, 256, 128)
    dim = -1

    def foo(self, a, b, c):
        y = a + b
        y = y.sum(self.dim)
        y = y.unsqueeze(self.dim)
        y = y.broadcast_to(self.shape) + b
        y = c + y.permute(0, 1, 3, 2)
        return y

    def test_basic_pointwise_cases(self):
        a, b = [torch.randn(self.shape, dtype=torch.float32, device="npu") for _ in range(2)]
        d = torch.randn(self.shape, dtype=torch.float32, device="npu")
        c = d.permute(0, 1, 3, 2).contiguous()
        func = torch.compile(self.foo, backend="inductor")
        r = func(a, b, c)
        r1 = self.foo(a, b, c)
        self.assertEqual(r, r1, atol=1e-3, rtol=1e-3)


    def trans_BNSD2SBH(self, x):
        """Trans data layout from BNSD to SBH"""
        return rearrange(x, 'b n s d -> s b (n d)').contiguous()

    def broadcast_and_trans_BNSD2SBH(self, x, h):
        """broadcast and trans a tensor from [b, n, s, 8] to [s, b, h]"""
        n = x.shape[1]
        d = h // n
        # [b, n, s, 8] -> [b, n, s, d]
        new_x = x[..., 0].unsqueeze(3)
        new_x = new_x.repeat(1, 1, 1, d)
        return self.trans_BNSD2SBH(new_x)

    def forward_update(self, prev_attn_out, prev_softmax_max, prev_softmax_sum,
                    cur_attn_out, cur_softmax_max, cur_softmax_sum):
        org_dtype = prev_attn_out.dtype
        softmax_max = torch.maximum(prev_softmax_max, cur_softmax_max)
        prev_scale = torch.exp(prev_softmax_max - softmax_max)
        cur_scale = torch.exp(cur_softmax_max - softmax_max)
        # update softmax_sum
        prev_softmax_sum_scaled = prev_softmax_sum * prev_scale
        cur_softmax_sum_scaled = cur_softmax_sum * cur_scale
        softmax_sum = prev_softmax_sum_scaled + cur_softmax_sum_scaled
        # out updating scale
        prev_out_scale = prev_softmax_sum_scaled / softmax_sum
        cur_out_scale = cur_softmax_sum_scaled / softmax_sum
        # [b, n, s, 8] -> [s, b, h]
        prev_out_scale_sbh = broadcast_and_trans_BNSD2SBH(prev_out_scale, prev_attn_out.shape[-1])
        cur_out_scale_sbh = broadcast_and_trans_BNSD2SBH(cur_out_scale, prev_attn_out.shape[-1])
        # update output
        attn_out = prev_attn_out * prev_out_scale_sbh + cur_attn_out * cur_out_scale_sbh
        attn_out = attn_out.to(org_dtype)
        return attn_out, softmax_max, softmax_sum

    def data_validation(self, forward_update_triton, prev_softmax_max, cur_softmax_max, prev_softmax_sum,
                        cur_softmax_sum, prev_attn_out, cur_attn_out):
        (attn_out, softmax_max, softmax_sum) = self.forward_update(prev_attn_out, prev_softmax_max, prev_softmax_sum,
                                                                   cur_attn_out, cur_softmax_max, cur_softmax_sum)

        (tt_attn_out, tt_softmax_max, tt_softmax_sum) = forward_update_triton(prev_attn_out,
                                                                              prev_softmax_max,
                                                                              prev_softmax_sum,
                                                                              cur_attn_out,
                                                                              cur_softmax_max,
                                                                              cur_softmax_sum)

        self.assertEqual(softmax_max, tt_softmax_max)
        self.assertEqual(softmax_sum, tt_softmax_sum)
        self.assertEqual(attn_out, tt_attn_out)

    def test_pointwise_cases(self):
        enable_npu_indexing_ori = torch_npu._inductor.config.enable_npu_indexing
        torch_npu._inductor.config.enable_npu_indexing = True
        (S, B, H, N) = (4096, 1, 1536, 12)
        DS = 2 * S
        DTYPE_ATTN = torch.float32
        DTYPE = torch.float32

        prev_attn_out = torch.randn((DS, B, H), dtype=DTYPE_ATTN).npu()
        prev_softmax_max = torch.rand((B, N, DS), dtype=DTYPE).npu().unsqueeze(3).repeat(1, 1, 1, F32_BLK_SIZE)
        prev_softmax_sum = torch.rand((B, N, DS), dtype=DTYPE).npu().unsqueeze(3).repeat(1, 1, 1, F32_BLK_SIZE)
        cur_attn_out = torch.randn((DS, B, H), dtype=DTYPE_ATTN).npu()
        cur_softmax_max = torch.rand((B, N, DS), dtype=DTYPE).npu().unsqueeze(3).repeat(1, 1, 1, F32_BLK_SIZE)
        cur_softmax_sum = torch.rand((B, N, DS), dtype=DTYPE).npu().unsqueeze(3).repeat(1, 1, 1, F32_BLK_SIZE)
        forward_update_triton_2s = torch.compile(self.forward_update, backend="inductor", options={"aggressive_fusion": True})
        self.data_validation(forward_update_triton_2s, prev_softmax_max, cur_softmax_max, prev_softmax_sum, cur_softmax_sum,
                             prev_attn_out, cur_attn_out)

        prev_attn_out_s = prev_attn_out.view(2, S, B, H)[1]
        prev_softmax_max_s = prev_softmax_max.view(B, N, 2, S, F32_BLK_SIZE)[:, :, 1, :, :]
        prev_softmax_sum_s = prev_softmax_sum.view(B, N, 2, S, F32_BLK_SIZE)[:, :, 1, :, :]
        cur_attn_out_s = torch.randn((S, B, H), dtype=DTYPE_ATTN).npu()
        cur_softmax_max_s = torch.rand((B, N, S), dtype=DTYPE).npu().unsqueeze(3).repeat(1, 1, 1, F32_BLK_SIZE)
        cur_softmax_sum_s = torch.rand((B, N, S), dtype=DTYPE).npu().unsqueeze(3).repeat(1, 1, 1, F32_BLK_SIZE)
        forward_update_triton = torch.compile(self.forward_update, backend="inductor")
        self.data_validation(forward_update_triton, prev_softmax_max_s, cur_softmax_max_s, prev_softmax_sum_s,
                             cur_softmax_sum_s, prev_attn_out_s, cur_attn_out_s)

        torch_npu._inductor.config.enable_npu_indexing = enable_npu_indexing_ori

if __name__ == "__main__":
    run_tests()
