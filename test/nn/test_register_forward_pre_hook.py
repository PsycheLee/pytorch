# Supplementary test cases for torch.nn.Module.register_forward_pre_hook on NPU
#
# API: register_forward_pre_hook(hook, *, prepend=False, with_kwargs=False)
#
# Coverage Dimension Table (only gaps not covered by upstream pytorch-2.7.1):
# +------------------------------------------+----------------------------------------------+------------------+
# | Coverage Item                            | Description                                  | Coverage Status  |
# +------------------------------------------+----------------------------------------------+------------------+
# | prepend=True + with_kwargs=True combined | Cross-combination of both optional params    | Added below      |
# | hook=None (abnormal)                     | Non-callable hook registered, error on call  | Added below      |
# +------------------------------------------+----------------------------------------------+------------------+
#
# Already covered by pytorch-2.7.1 (test/nn/test_module_hooks.py):
#   - hook (callable): test_forward_pre_hooks, test_kwarg_hooks, test_hook_forward_preforward_writable
#   - prepend=True/False ordering: test_forward_pre_hooks (5 hooks, order [4,0,1,2,3])
#   - with_kwargs=True: test_kwarg_hooks (bias mutation)
#   - with_kwargs=False (default): test_forward_pre_hooks
#   - Hook returning None: test_forward_pre_hooks (implicit)
#   - Hook returning modified input: test_hook_forward_preforward_writable (relu transform)
#   - Multiple hooks: test_forward_pre_hooks (5 hooks), test_mixed_hooks
#   - Handle removal: test_remove_kwarg_hooks, test_module_forward_preforward_hook_removable
#   - Self-removing hook: test_module_forward_preforward_hook_removable
#   - Hook raising exception: test_always_called_forward_hooks (ctx_setup_failure_hook)
#   - Mixed hook types: test_mixed_hooks (pre + forward + backward)
#   - Global vs local ordering: test_global_and_local_hooks_order

import torch
import torch.nn as nn
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests

device = 'npu:0'
torch.npu.set_device(device)


class KwargModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(10, 5)

    def forward(self, x, scale=None):
        if scale is not None:
            x = x * scale
        return self.linear(x)


class TestRegisterForwardPreHookGaps(TestCase):

    def test_prepend_true_with_kwargs_true_combined(self):
        """prepend and with_kwargs used together: kwarg hook prepended before existing hooks"""
        model = KwargModel().to(device)
        x = torch.randn(2, 10, device=device)
        scale = torch.tensor(2.0, device=device)
        order = []

        def plain_hook(module, inputs):
            order.append('plain')

        def kwarg_hook(module, args, kwargs):
            order.append('kwarg')
            kwargs['scale'] = kwargs.get('scale', scale) * 3.0
            return args, kwargs

        model.register_forward_pre_hook(plain_hook)
        model.register_forward_pre_hook(
            kwarg_hook, prepend=True, with_kwargs=True
        )
        output = model(x, scale=scale)
        # kwarg_hook should run first (prepend=True), then plain_hook
        self.assertEqual(order, ['kwarg', 'plain'])
        # scale was 2.0, kwarg_hook multiplies by 3.0 -> effective scale 6.0
        expected = model.linear(x * 6.0)
        self.assertRtolEqual(
            output.detach().cpu().numpy(),
            expected.detach().cpu().numpy()
        )

    def test_hook_none_abnormal(self):
        """Registering None as hook should fail at forward time (abnormal input)"""
        model = nn.Linear(10, 5).to(device)
        x = torch.randn(2, 10, device=device)
        model.register_forward_pre_hook(None)
        with self.assertRaises(TypeError):
            model(x)


if __name__ == "__main__":
    run_tests()
