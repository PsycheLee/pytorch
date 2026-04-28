# Supplementary test cases for torch.nn.ModuleDict on NPU
#
# API: ModuleDict(modules: Optional[Mapping[str, Module]] = None)
# Methods: __getitem__, __setitem__, __delitem__, __len__, __iter__,
#          __contains__, clear, pop, keys, items, values, update
#
# Coverage Dimension Table (only gaps not covered by upstream pytorch-2.7.1):
# +------------------------------------------+----------------------------------------------+------------------+
# | Coverage Item                            | Description                                  | Coverage Status  |
# +------------------------------------------+----------------------------------------------+------------------+
# | modules=None (empty constructor)         | Param empty/non-empty: construct with None   | Added below      |
# | modules=list of key-value pairs          | Param type: iterable of (str, Module) pairs  | Added below      |
# | __setitem__ with non-Module value        | Abnormal: assign non-Module raises TypeError | Added below      |
# +------------------------------------------+----------------------------------------------+------------------+
#
# Already covered by pytorch-2.7.1 (test/test_nn.py::TestNN.test_ModuleDict):
#   - Constructor from OrderedDict
#   - __getitem__ / __setitem__ / __delitem__
#   - __len__, __iter__, __contains__
#   - keys(), items(), values()
#   - update() from list of pairs, OrderedDict, dict, ModuleDict, named_children
#   - pop() with key
#   - clear()
#   - Error: update(nn.ReLU()) -> TypeError
#   - Error: update([nn.ReLU()]) -> TypeError
#   - Error: update([[nn.ReLU()]]) -> ValueError
#   - Error: module_dict[1] = nn.ReLU() -> TypeError (non-string key)
#   - forward() -> NotImplementedError
#
# Already covered by pytorch_npu (test/nn/test_modules_api.py):
#   - Constructor from plain dict on NPU
#   - __contains__, __setitem__, __delitem__, values() on NPU device

import torch
import torch.nn as nn
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests

device = 'npu:0'
torch.npu.set_device(device)


class TestModuleDictAPIGaps(TestCase):

    def test_constructor_none(self):
        """Construct ModuleDict with modules=None (default), should be empty"""
        md = nn.ModuleDict()
        self.assertEqual(len(md), 0)
        self.assertEqual(list(md.keys()), [])

        md_explicit = nn.ModuleDict(None)
        self.assertEqual(len(md_explicit), 0)

    def test_constructor_list_of_pairs(self):
        """Construct ModuleDict from iterable of (key, module) pairs"""
        pairs = [
            ('linear', nn.Linear(10, 5)),
            ('relu', nn.ReLU()),
        ]
        md = nn.ModuleDict(pairs).to(device)
        self.assertEqual(len(md), 2)
        self.assertIn('linear', md)
        self.assertIn('relu', md)
        self.assertIsInstance(md['linear'], nn.Linear)

    def test_setitem_non_module_value_error(self):
        """Assigning a non-Module value via __setitem__ should raise TypeError"""
        md = nn.ModuleDict()
        with self.assertRaises(TypeError):
            md['a'] = "not_a_module"
        with self.assertRaises(TypeError):
            md['b'] = torch.randn(3, 5)
        with self.assertRaises(TypeError):
            md['c'] = 42


if __name__ == "__main__":
    run_tests()
