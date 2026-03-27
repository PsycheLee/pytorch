# Supplementary test cases for torch.nn.ModuleList on NPU
#
# API: ModuleList(modules: Optional[Iterable[Module]] = None)
# Methods: __getitem__, __setitem__, __delitem__, __len__,
#          __iadd__, __add__, insert, append, extend, pop
#
# Coverage Dimension Table (only gaps not covered by upstream pytorch-2.7.1):
# +------------------------------------------+----------------------------------------------+------------------+
# | Coverage Item                            | Description                                  | Coverage Status  |
# +------------------------------------------+----------------------------------------------+------------------+
# | modules=generator (constructor type)     | Param type: generator expression as input    | Added below      |
# | __getitem__ out-of-range (abnormal)      | Boundary: index beyond list length           | Added below      |
# +------------------------------------------+----------------------------------------------+------------------+
#
# Already covered by pytorch-2.7.1 (test/test_nn.py::TestNN.test_ModuleList):
#   - Constructor from list
#   - __getitem__ with int, negative, slice, tensor index
#   - __setitem__ with int, negative, tensor index
#   - __delitem__ with int ([-1]) and slice ([1::2])
#   - += (list), + (ModuleList)
#   - insert(1, ...), append, extend
#   - extend from Sequential.modules()
#   - pop(1)
#   - Slice equality comparisons ([1:], [3:], [:-1], [:-3], [::-1])
#   - Error: += nn.ReLU() -> TypeError
#   - Error: extend(nn.ReLU()) -> TypeError
#   - forward() -> NotImplementedError
#
# Already covered by pytorch_npu (test/nn/test_modules_api.py):
#   - Constructor from list on NPU
#   - __getitem__, append, insert, pop(index), len, iteration on NPU

import torch
import torch.nn as nn
import torch_npu

from torch_npu.testing.testcase import TestCase, run_tests

device = 'npu:0'
torch.npu.set_device(device)


class TestModuleListAPIGaps(TestCase):

    def test_constructor_from_generator(self):
        """Construct ModuleList from a generator expression"""
        ml = nn.ModuleList(nn.Linear(10, 10) for _ in range(5))
        self.assertEqual(len(ml), 5)
        for module in ml:
            self.assertIsInstance(module, nn.Linear)

    def test_getitem_out_of_range(self):
        """Indexing beyond the valid range should raise IndexError"""
        ml = nn.ModuleList([nn.Linear(10, 5)])
        with self.assertRaises(IndexError):
            _ = ml[5]
        with self.assertRaises(IndexError):
            _ = ml[-2]


if __name__ == "__main__":
    run_tests()
