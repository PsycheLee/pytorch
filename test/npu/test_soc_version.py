import torch
import torch_npu.npu.utils as utils
import torch_npu
import torch_npu._C

from torch_npu.testing._internal.testcase import TestCase, run_tests


class TestSocVersion(TestCase):

    def test_get_soc_version(self):
        soc_version = utils.get_soc_version()
        self.assertTrue(soc_version >= -1)


if __name__ == "__main__":
    run_tests()
