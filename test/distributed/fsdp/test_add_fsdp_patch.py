from unittest.mock import patch

import torch
from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup
import torch_npu.distributed.fsdp._add_fsdp_patch as add_fsdp_patch
from torch_npu.testing.testcase import TestCase, run_tests


class TestAddFsdpPatch(TestCase):
    def test_apply_fsdp_patch_does_not_override_finalize_backward_or_get_param_inputs(self):
        original_finalize_backward = FSDPParamGroup.finalize_backward
        original_get_param_inputs = (
            torch.distributed.fsdp._fully_shard._fsdp_collectives._get_param_all_gather_inputs
        )
        add_fsdp_patch._apply_fsdp_patch()
        self.assertIs(FSDPParamGroup.finalize_backward, original_finalize_backward)
        self.assertIs(
            torch.distributed.fsdp._fully_shard._fsdp_collectives._get_param_all_gather_inputs,
            original_get_param_inputs,
        )
        self.assertEqual(
            FSDPParamGroup.finalize_backward.__module__,
            "torch.distributed.fsdp._fully_shard._fsdp_param_group",
        )

    def test_all_gather_copy_in_calls_torch_foreach_copy_non_blocking(self):
        all_gather_inputs = [torch.tensor([1.0, 2.0]), torch.tensor([3.0])]
        all_gather_output = torch.zeros(6)
        inp_split_sizes = [2, 1]
        all_gather_input_numel = 3
        rank = 1

        with patch("torch._foreach_copy_") as mock_foreach_copy:
            all_gather_input, all_gather_output_ret = add_fsdp_patch._patched_all_gather_copy_in(
                all_gather_inputs=all_gather_inputs,
                all_gather_output=all_gather_output,
                inp_split_sizes=inp_split_sizes,
                all_gather_input_numel=all_gather_input_numel,
                rank=rank,
            )

        mock_foreach_copy.assert_called_once()
        _, kwargs = mock_foreach_copy.call_args
        self.assertTrue(kwargs.get("non_blocking", False))
        self.assertEqual(all_gather_input.numel(), all_gather_input_numel)
        self.assertIs(all_gather_output_ret, all_gather_output)

    def test_native_get_param_all_gather_inputs_on_npu(self):
        if not hasattr(torch, "npu") or not torch.npu.is_available():
            self.skipTest("NPU is not available")

        from torch.distributed.fsdp._fully_shard._fsdp_collectives import (
            _get_param_all_gather_inputs,
        )
        from torch.distributed.fsdp._fully_shard._fsdp_param import ShardedState

        class MockFSDPParam:
            pass

        fsdp_param = MockFSDPParam()
        fsdp_param.param_dtype = torch.float32
        fsdp_param.offload_to_cpu = False
        fsdp_param._sharded_local_tensor = torch.empty(0, device="npu")
        fsdp_param.sharded_state = ShardedState.SHARDED
        fsdp_param._sharded_param_data = torch.randn(8, device="npu", dtype=torch.float32)
        fsdp_param._sharded_post_forward_param_data = torch.randn(
            8, device="npu", dtype=torch.float32
        )
        fsdp_param.device = torch.device("npu")
        fsdp_param.all_gather_inputs = [
            torch.zeros(8, device="npu", dtype=torch.float32)
        ]

        out = _get_param_all_gather_inputs([fsdp_param])
        self.assertEqual(len(out), 1)
        self.assertEqual(len(out[0]), 1)
        self.assertEqual(out[0][0].device.type, "npu")
        self.assertEqual(out[0][0], fsdp_param._sharded_param_data)


if __name__ == "__main__":
    run_tests()