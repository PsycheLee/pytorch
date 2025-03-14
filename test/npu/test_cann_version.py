import re

import torch
import torch_npu
from torch.testing._internal.common_utils import TestCase, run_tests
from torch_npu.utils.collect_env import get_cann_version as get_cann_version_from_env
from torch_npu.npu.utils import get_cann_version, _current_version_not_less


class TestCANNversion(TestCase):
    def test_get_cann_version(self):
        version_env = get_cann_version_from_env()
        version = get_cann_version(mode="CANN")
        if version_env >= "8.1.RC1":

            is_match = (re.match("([0-9]+).([0-9]+).RC([0-9]+)", version)
                        or re.match("([0-9]+).([0-9]+).([0-9]+)", version)
                        or re.match("([0-9]+).([0-9]+).T([0-9]+)", version)
                        or re.match("([0-9]+).([0-9]+).RC([0-9]+).alpha([0-9]+)", version))
            self.assertTrue(is_match, "The format of cann version is invalid.")
        else:

            self.assertEqual(version, "")


    def test_compare_cann_version(self):
        version_env = get_cann_version_from_env()
        if version_env >= "8.1.RC1":
            result = _current_version_not_less("8.1.RC1", mode="CANN")
            self.assertTrue(result, "the result from _current_version_not_less is False")
        else:
            with self.assertRaisesRegex(RuntimeError,
                    "When the boundaryVersion is less than \"8.1.RC1\", this function is not supported"):
                _current_version_not_less("7.0.0", "CANN")


if __name__ == "__main__":
    run_tests()



