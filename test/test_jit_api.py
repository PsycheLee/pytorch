# Owner(s): ["oncall: jit"]
"""
Add validation cases for torch.jit APIs:
1. Official jit test files lack sufficient validation for some torch.jit APIs, so this file is added.
2. This file validates:
torch.jit.onednn_fusion_enabled
torch.jit.enable_onednn_fusion
(extendable)
3. This file validates torch.jit.ScriptModule.register_module, torch.jit.ScriptModule.register_parameter (extendable). On NPU, this APIs are intercepted by torch_npu and raise RuntimeError regardless of whether they are called inside or outside __init__.
"""

import os
import tempfile

import torch
import torch.nn as nn
from torch.testing._internal.common_utils import TestCase, run_tests


class TestOneDNNJitAPI(TestCase):
    def setUp(self):
        self.original_state = torch.jit.onednn_fusion_enabled()
        super().setUp()

    def tearDown(self):
        torch.jit.enable_onednn_fusion(self.original_state)
        super().tearDown()

    def test_onednn_fusion_enabled_returns_bool(self):
        result = torch.jit.onednn_fusion_enabled()
        self.assertIsInstance(result, bool)

    def test_onednn_fusion_enable_disable_roundtrip(self):
        torch.jit.enable_onednn_fusion(True)
        self.assertEqual(torch.jit.onednn_fusion_enabled(), True)

        torch.jit.enable_onednn_fusion(False)
        self.assertEqual(torch.jit.onednn_fusion_enabled(), False)

class SubModule(torch.jit.ScriptModule):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(2, 2))

    def forward(self, x):
        return x + self.weight


class SimpleModule(torch.jit.ScriptModule):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(2, 2)

    def forward(self, x):
        return self.fc(x)


class ModuleWithSub(torch.jit.ScriptModule):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(2, 2)
        self.register_module("sub", SubModule())

    def forward(self, x):
        return self.fc(x) + self.sub(x)


class ModuleWithDropout(torch.jit.ScriptModule):
    def __init__(self):
        super().__init__()
        self.drop = nn.Dropout(0.5)
        self.register_module("drop", None)

    def forward(self, x):
        return x


class ModuleWithBias(torch.jit.ScriptModule):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.randn(2))
        self.register_parameter("bias", None)

    def forward(self, x):
        return x


class ModuleWithIllegalParam(torch.jit.ScriptModule):
    def __init__(self):
        super().__init__()
        self.register_parameter("p", torch.randn(3))

    def forward(self, x):
        return x


class ModuleWithIllegalModule(torch.jit.ScriptModule):
    def __init__(self):
        super().__init__()
        self.register_module("m", [1, 2, 3])

    def forward(self, x):
        return x


class ModuleWithExtra(torch.jit.ScriptModule):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(2, 2)
        self.register_module("extra", SubModule())

    def forward(self, x):
        return self.fc(x)


class ModuleWithNewParam(torch.jit.ScriptModule):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(2, 2)
        self.register_parameter("new_param", nn.Parameter(torch.randn(2, 2)))

    def forward(self, x):
        return self.fc(x)


class ModuleWithExtraParam(torch.jit.ScriptModule):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(2, 2)
        self.register_parameter("extra_p", nn.Parameter(torch.randn(2, 2)))

    def forward(self, x):
        return self.fc(x)


class TestScriptModuleRegisterModuleAndParameter(TestCase):
    """CPU-side tests for ScriptModule register_module and register_parameter."""

    def test_register_module_in_init(self):
        """TC01: Register module during init, verify it is captured."""
        mod = ModuleWithSub()
        self.assertTrue(hasattr(mod, "sub"))
        self.assertIsInstance(mod.sub, torch.jit.ScriptModule)
        x = torch.randn(2, 2)
        out = mod(x)
        self.assertEqual(out.shape, (2, 2))

    def test_register_module_after_init_raises(self):
        """TC02: Register module after init should raise RuntimeError."""
        mod = SimpleModule()
        with self.assertRaises(RuntimeError):
            mod.register_module("new_linear", nn.Linear(2, 2))

    def test_register_parameter_after_init_raises(self):
        """TC03: Register parameter after init should raise AttributeError."""
        mod = SimpleModule()
        with self.assertRaises(AttributeError):
            mod.register_parameter("new_weight", nn.Parameter(torch.randn(2, 2)))

    def test_register_module_duplicate_name_raises(self):
        """TC04: Override existing module should raise RuntimeError."""
        mod = SimpleModule()
        with self.assertRaises(RuntimeError):
            mod.register_module("fc", nn.Linear(4, 4))

    def test_register_parameter_duplicate_name_raises(self):
        """TC05: Override existing parameter should raise AttributeError."""
        mod = SimpleModule()
        with self.assertRaises(AttributeError):
            mod.register_parameter("weight", nn.Parameter(torch.randn(3, 3)))

    def test_register_module_none_removes_module(self):
        """TC06: Pass None to delete submodule during init."""
        mod = ModuleWithDropout()
        self.assertNotIn("drop", mod._modules)

    def test_register_parameter_none_removes_parameter(self):
        """TC07: Pass None to delete parameter during init."""
        mod = ModuleWithBias()
        param_names = [name for name, _ in mod.named_parameters()]
        self.assertNotIn("bias", param_names)

    def test_register_parameter_illegal_type(self):
        """TC08: Register normal Tensor as parameter should raise TypeError."""
        with self.assertRaises(TypeError):
            ModuleWithIllegalParam()

    def test_register_module_illegal_type(self):
        """TC09: Register non-Module as submodule should raise TypeError."""
        with self.assertRaises(TypeError):
            ModuleWithIllegalModule()

    def test_save_load_with_dynamically_registered_module(self):
        """TC10: Serialize model with registered components."""
        mod = ModuleWithExtra()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "model.pt")
            torch.jit.save(mod, path)
            loaded = torch.jit.load(path)
            self.assertTrue(hasattr(loaded, "extra"))
            self.assertIsInstance(loaded.extra, nn.Module)

    def test_optimizer_with_new_parameter(self):
        """TC11: Parameter gradients and optimizer interaction."""
        mod = ModuleWithNewParam()
        new_param = dict(mod.named_parameters())["new_param"]
        params = list(mod.parameters())
        self.assertIn(new_param, params)
        x = torch.randn(2, 2)
        out = mod(x)
        loss = out.sum()
        loss.backward()
        self.assertIsNone(new_param.grad)

    def test_freeze_after_register(self):
        """TC12: Combine with torch.jit.freeze."""
        mod = ModuleWithExtraParam()
        mod.eval()
        frozen_mod = torch.jit.freeze(mod)
        self.assertTrue(hasattr(frozen_mod, "extra_p"))


class TestScriptModuleRegisterModuleAndParameterNPU(TestCase):
    """NPU-side tests: register_module and register_parameter are not supported on NPU."""

    def test_register_module_in_init_not_supported(self):
        """TC13: register_module in __init__ is not supported on NPU."""

        class ModuleWithSubNPU(torch.jit.ScriptModule):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(2, 2)
                self.register_module("sub", nn.Linear(2, 2))

            def forward(self, x):
                return self.fc(x)

        with torch.device("npu"):
            with self.assertRaises(RuntimeError):
                ModuleWithSubNPU()

    def test_register_parameter_in_init_not_supported(self):
        """TC14: register_parameter in __init__ is not supported on NPU."""

        class ModuleWithParamNPU(torch.jit.ScriptModule):
            def __init__(self):
                super().__init__()
                self.fc = nn.Linear(2, 2)
                self.register_parameter("p", nn.Parameter(torch.randn(2, 2)))

            def forward(self, x):
                return self.fc(x)

        with torch.device("npu"):
            with self.assertRaises(RuntimeError):
                ModuleWithParamNPU()

    def test_register_module_after_init_not_supported(self):
        """TC15: register_module after init is not supported on NPU."""
        with torch.device("npu"):
            mod = SimpleModule()
            with self.assertRaises(RuntimeError):
                mod.register_module("sub", nn.Linear(2, 2))

    def test_register_parameter_after_init_not_supported(self):
        """TC16: register_parameter after init is not supported on NPU."""
        with torch.device("npu"):
            mod = SimpleModule()
            with self.assertRaises(RuntimeError):
                mod.register_parameter("p", nn.Parameter(torch.randn(2, 2)))

if __name__ == "__main__":
    run_tests()
