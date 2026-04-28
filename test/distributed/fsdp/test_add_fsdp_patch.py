from unittest.mock import patch

import torch
from torch.distributed.fsdp._fully_shard._fsdp_param_group import FSDPParamGroup
import torch_npu.distributed.fsdp._add_fsdp_patch as add_fsdp_patch
from torch.distributed.fsdp._fully_shard._fsdp_param import ShardedState
from torch_npu.testing.testcase import TestCase, run_tests


class TestAddFsdpPatch(TestCase):
    def test_apply_fsdp_patch_does_not_override_finalize_backward(self):
        original_finalize_backward = FSDPParamGroup.finalize_backward
        add_fsdp_patch._apply_fsdp_patch()
        self.assertIs(FSDPParamGroup.finalize_backward, original_finalize_backward)
        self.assertEqual(
            FSDPParamGroup.finalize_backward.__module__,
            "torch.distributed.fsdp._fully_shard._fsdp_param_group",
        )

    def test_get_param_all_gather_inputs_no_foreach_copy(self):
        with patch('torch.distributed.fsdp._fully_shard._fsdp_common.compiled_autograd_enabled', return_value=False):
            class MockFSDPParam:
                def __init__(self):
                    self.param_dtype = torch.float32
                    self.offload_to_cpu = True
                    self._sharded_local_tensor = torch.tensor([1.0, 2.0])
                    self.sharded_state = ShardedState.SHARDED
                    self._sharded_param_data = torch.tensor([3.0, 4.0])
                    self._sharded_post_forward_param_data = torch.tensor([5.0, 6.0])
                    self.device = torch.device("cpu")
                    self.all_gather_inputs = [torch.tensor([7.0, 8.0])]

            fsdp_param = MockFSDPParam()
            fsdp_params = [fsdp_param]
            with patch("torch._foreach_copy_") as mock_foreach_copy:
                result = add_fsdp_patch._patched_get_param_all_gather_inputs(fsdp_params)

            mock_foreach_copy.assert_not_called()
            self.assertEqual(len(result), 1)
            self.assertEqual(len(result[0]), 1)
            self.assertEqual(result[0][0], torch.tensor([7.0, 8.0]))

    def test_get_param_all_gather_inputs_calls_torch_foreach_copy(self):
        with patch('torch.distributed.fsdp._fully_shard._fsdp_common.compiled_autograd_enabled', return_value=False):
            class MockFSDPParam:
                def __init__(self):
                    self.param_dtype = torch.float32
                    self.offload_to_cpu = False
                    self._sharded_local_tensor = torch.tensor([1.0, 2.0])
                    self.sharded_state = ShardedState.SHARDED
                    self._sharded_param_data = torch.tensor([3.0, 4.0])
                    self._sharded_post_forward_param_data = torch.tensor([5.0, 6.0])
                    self.device = torch.device("cpu")
                    self.all_gather_inputs = [torch.tensor([7.0, 8.0])]

            fsdp_param = MockFSDPParam()
            with patch("torch._foreach_copy_") as mock_foreach_copy:
                result = add_fsdp_patch._patched_get_param_all_gather_inputs([fsdp_param])

            mock_foreach_copy.assert_called_once()
            self.assertEqual(len(result), 1)
            self.assertEqual(len(result[0]), 1)

    def test_get_param_all_gather_inputs_compiled_autograd(self):
        with patch('torch.distributed.fsdp._fully_shard._fsdp_common.compiled_autograd_enabled', return_value=True):
            class MockFSDPParam:
                def __init__(self):
                    self.all_gather_inputs = [torch.tensor([3.0, 4.0])]
                    self.param_dtype = torch.float32
                    self.offload_to_cpu = False
                    self._sharded_local_tensor = torch.tensor([1.0, 2.0])
                    self.sharded_state = ShardedState.SHARDED
                    self._sharded_param_data = torch.tensor([3.0, 4.0])
                    self._sharded_post_forward_param_data = torch.tensor([5.0, 6.0])
                    self.device = torch.device("cpu")

            fsdp_param = MockFSDPParam()
            result = add_fsdp_patch._patched_get_param_all_gather_inputs([fsdp_param])
            self.assertEqual(result, [fsdp_param.all_gather_inputs])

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


if __name__ == "__main__":
    run_tests()