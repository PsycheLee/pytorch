import numpy as np
import torch
from torch.distributed._tensor import distribute_tensor, Replicate, Shard
from torch.testing._internal.common_utils import (
    instantiate_parametrized_tests,
    parametrize
)

import torch_npu
from torch_npu.testing.testcase import run_tests
from torch_npu.testing._internal.common_dtensor import NPUDTensorTestBase
from torch_npu.testing.common_distributed import with_comms, skipIfUnsupportMultiNPU


def get_atten_mask(shape, sparse_mode=0, pre_tokens=65536, next_tokens=65536):
    atten_mask = None
    if sparse_mode == 0:
        atten_mask_u = np.triu(np.ones(shape), k=pre_tokens + 1)
        atten_mask_l = np.tril(np.ones(shape), k=-next_tokens - 1)
        atten_masks = atten_mask_u + atten_mask_l
        atten_mask = torch.tensor(atten_masks).to(torch.float16).bool().npu()
    elif sparse_mode in [2, 3, 4]:
        atten_masks = torch.from_numpy(np.triu(np.ones([2048, 2048]), k=1))
        atten_mask = torch.tensor(atten_masks).to(torch.float16).bool().npu()

    return atten_mask


class TestAttentionOps(NPUDTensorTestBase):
    @skipIfUnsupportMultiNPU(4)
    @with_comms
    @parametrize(
        "sparse_mode,pre_tokens,next_tokens",
        [
            (0, 128, 128),
            (1, 65536, 65536),
            (2, 65536, 0),
            (3, 65536, 0),
            (4, 128, 128)
        ]
    )
    def test_npu_fusion_attention_forward_bnsd(self, sparse_mode, pre_tokens, next_tokens):
        device_mesh = self.build_device_mesh()

        B = 4
        N = 8
        S = 32
        D = 32
        shape = (B, N, S, D)
        query = torch.randn(shape, dtype=torch.float32, device="npu")
        key = torch.randn(shape, dtype=torch.float32, device="npu")
        value = torch.randn(shape, dtype=torch.float32, device="npu")

        scale = 0.08838

        atten_mask = get_atten_mask(shape, sparse_mode, pre_tokens, next_tokens)
        result = torch_npu.npu_fusion_attention(
            query, key, value, head_num=N, input_layout="BNSD", scale=scale, sparse_mode=sparse_mode,
            atten_mask=atten_mask, pre_tockens=pre_tokens, next_tockens=next_tokens
        )

        def test_placement_comb(query_placements, key_placements, value_placements, atten_mask_placements):
            dist_query = distribute_tensor(query, device_mesh, query_placements)
            dist_key = distribute_tensor(key, device_mesh, key_placements)
            dist_value = distribute_tensor(value, device_mesh, value_placements)
            dist_atten_mask = distribute_tensor(
                atten_mask, device_mesh, atten_mask_placements
            ) if atten_mask is not None else None
            dist_result = torch_npu.npu_fusion_attention(
                dist_query, dist_key, dist_value, head_num=8, input_layout="BNSD", scale=scale,
                sparse_mode=sparse_mode, atten_mask=dist_atten_mask,
                pre_tockens=pre_tokens, next_tockens=next_tokens
            )
            self.assertEqual(dist_result[0].full_tensor(), result[0])
            self.assertEqual(dist_result[1].full_tensor(), result[1])
            self.assertEqual(dist_result[2].full_tensor(), result[2])

        placements = [Shard(0), Shard(1), Replicate()] # dp, tp, replicate
        # for placement in placements:
        #     test_placement_comb([placement], [placement], [placement], [placement])
        import itertools
        combs = itertools.product(placements, placements, placements, placements)
        for placement0, placement1, placement2, placement3 in combs:
            test_placement_comb([placement0], [placement1], [placement2], [placement3])


instantiate_parametrized_tests(TestAttentionOps)


if __name__ == "__main__":
    run_tests()