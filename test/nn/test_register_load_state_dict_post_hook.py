# Supplementary test cases for torch.nn.Module.register_load_state_dict_post_hook on NPU
#
# API: register_load_state_dict_post_hook(hook) -> RemovableHandle
#      hook signature: hook(module, incompatible_keys) -> None
#
# Coverage Dimension Table (only gaps not covered by upstream pytorch-2.7.1):
# +------------------------------------------+----------------------------------------------+------------------+
# | Coverage Item                            | Description                                  | Coverage Status  |
# +------------------------------------------+----------------------------------------------+------------------+
# | Multiple concurrent hooks ordering       | Two hooks both active, verify execution order| Added below      |
# | Hook raising exception                   | Exception in hook propagates to caller       | Added below      |
# | Real missing keys (not hook-injected)    | Load partial state_dict, hook sees real keys | Added below      |
# +------------------------------------------+----------------------------------------------+------------------+
#
# Already covered by pytorch-2.7.1 (test/nn/test_module_hooks.py::TestStateDictHooks):
#   - test_load_state_dict_post_hook:
#       * Hook invocation on nested module inside ModuleList
#       * Hook mutating incompatible_keys (append missing/unexpected)
#       * strict=True raises with hook-added keys
#       * strict=False returns modified keys
#       * handle.remove() stops hook from firing
#       * Second hook clearing incompatible_keys, strict=True succeeds
#       * Extra key in state_dict with hook clearing unexpected_keys
#   - test_load_state_dict_post_hook_backward_compatibility:
#       * Legacy modules without _load_state_dict_post_hooks (pickle load)
#       * Hook registration and invocation on legacy module

import torch
import torch.nn as nn
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests

device = 'npu:0'
torch.npu.set_device(device)


class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 5)
        self.bn = nn.BatchNorm1d(5)

    def forward(self, x):
        return self.bn(self.linear(x))


class TestRegisterLoadStateDictPostHookGaps(TestCase):

    def test_multiple_concurrent_hooks_ordering(self):
        """Two hooks registered simultaneously should both fire in registration order"""
        model = SimpleModel().to(device)
        sd = model.state_dict()
        order = []

        def hook_a(module, incompatible_keys):
            order.append('A')

        def hook_b(module, incompatible_keys):
            order.append('B')

        model.register_load_state_dict_post_hook(hook_a)
        model.register_load_state_dict_post_hook(hook_b)
        model.load_state_dict(sd)
        self.assertEqual(order, ['A', 'B'])

    def test_hook_exception_propagation(self):
        """Exception raised in post-hook should propagate to the caller"""
        model = SimpleModel().to(device)
        sd = model.state_dict()

        def bad_hook(module, incompatible_keys):
            raise RuntimeError("intentional hook error")

        model.register_load_state_dict_post_hook(bad_hook)
        with self.assertRaisesRegex(RuntimeError, "intentional hook error"):
            model.load_state_dict(sd)

    def test_real_missing_keys_visible_to_hook(self):
        """Hook should see actual missing keys from an incomplete state_dict"""
        model = SimpleModel().to(device)
        sd = model.state_dict()
        del sd['linear.weight']
        seen_missing = []

        def hook(module, incompatible_keys):
            seen_missing.extend(incompatible_keys.missing_keys)

        model.register_load_state_dict_post_hook(hook)
        model.load_state_dict(sd, strict=False)
        self.assertIn('linear.weight', seen_missing)


if __name__ == "__main__":
    run_tests()
