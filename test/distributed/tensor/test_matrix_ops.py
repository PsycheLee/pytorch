import itertools

import torch
from torch.distributed._tensor import distribute_tensor, Replicate, Shard

import torch_npu
from torch_npu.testing.testcase import run_tests
from torch_npu.testing._internal.common_dtensor import NPUDTensorTestBase
from torch_npu.testing.common_distributed import with_comms, skipIfUnsupportMultiNPU


class TestAllGatherBaseMmOp(NPUDTensorTestBase):
    def _get_global_tensor(self, x1_list, x2_list, bias_list=None, x1_scale_list=None, x2_scale_list=None):
        # Example:
        # x1_rank0 = [[1, 1]], x2_rank0 = [[2], [2]], x1_rank1 = [[3, 3]], x2_rank1 = [[4], [4]]
        # output_rank0 = [[1, 1], [3, 3]] @ [[2], [2]] = [[4], [12]]
        # output_rank1 = [[1, 1], [3, 3]] @ [[4], [4]] = [[8], [24]]
        # in global view: x1 = [[1, 1], [3, 3]], x2 = [[2, 4], [2, 4]]
        #                 output = x1 @ x2 = [[4, 8], [12, 24]]
        x1 = torch.cat(x1_list, dim=0)
        x2 = torch.cat(x2_list, dim=1)
        output = torch.mm(x1, x2)
        if bias_list is not None:
            bias = torch.cat(bias_list, dim=0)
            output += bias
        if x1_scale_list is not None and x2_scale_list is not None:
            x1_scale = torch.cat(x1_scale_list, dim=0)
            x2_scale = torch.cat(x2_scale_list, dim=1)
            output = x1_scale * x2_scale * output
        gather_out = x1

        return x1, x2, output, gather_out

    @skipIfUnsupportMultiNPU(4)
    @with_comms
    def test_npu_all_gather_base_mm(self):
        mesh = self.build_device_mesh()

        m, k, n = 8, 256, 16
        dtype = torch.bfloat16
        x1_list = []
        x2_list = []
        for _ in range(self.world_size):
            x1_list.append(torch.randn(m, k, dtype=dtype, device="npu"))
            x2_list.append(torch.randn(k, n, dtype=dtype, device="npu"))

        global_x1, global_x2, global_output, global_gather_out = self._get_global_tensor(x1_list, x2_list)

        group = mesh.get_group()
        if torch.__version__ > '2.0':
            hcom_name = group._get_backend(torch.device('npu')).get_hccl_comm_name(self.rank)
        else:
            hcom_name = group.get_hccl_comm_name(self.rank)

        output, gather_out = torch_npu.npu_all_gather_base_mm(
            x1_list[self.rank], x2_list[self.rank], hcom_name, self.world_size
        )

        def test_placement_comb(x1_placements, x2_placements):
            dist_x1 = distribute_tensor(global_x1, mesh, x1_placements)
            dist_x2 = distribute_tensor(global_x2, mesh, x2_placements)
            dist_output, dist_gather_out = torch_npu.npu_all_gather_base_mm(
                dist_x1, dist_x2, hcom_name, self.world_size
            )
            self.assertEqual(dist_output.full_tensor(), global_output.to(dtype))
            self.assertEqual(dist_gather_out.full_tensor(), global_gather_out.to(dtype))
            self.assertEqual(dist_output.redistribute(placements=[Shard(1)]).to_local(), output)
            self.assertEqual(dist_gather_out.to_local(), gather_out)

        placement = [Shard(0), Shard(1), Replicate()]
        placement_combs = itertools.product(placement, placement)
        for comb in placement_combs:
            test_placement_comb([comb[0]], [comb[1]])


if __name__ == "__main__":
    run_tests()