from torch_npu.testing.testcase import TestCase, run_tests
from torch_npu.testing.decorator import Dtypes, Formats, instantiate_ops_tests
from torch_npu.testing.common_methods_invocations import op_db
from torch_npu.testing.common_utils import set_npu_device

__all__ = ["TestCase", "run_tests", "Dtypes", "Formats", "instantiate_ops_tests", "op_db", "set_npu_device"]
