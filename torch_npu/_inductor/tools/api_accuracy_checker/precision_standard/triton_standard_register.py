import os

from msprobe.core.common.file_utils import load_yaml
from msprobe.core.common.const import CompareConst
from msprobe.pytorch.api_accuracy_checker.precision_standard.standard_register import StandardRegistry


cur_dir = os.path.dirname(os.path.realpath(__file__))
standard_yaml_path = os.path.join(cur_dir, 'triton_op_precision_standard.yaml')
apis = load_yaml(standard_yaml_path)
absolute_standard_api_list = apis.get('AbsoluteThreshStandard')
binary_standard_api_list = apis.get('BinaryCompareStandard')
ulp_standard_api_list = apis.get('ULPStandard')
thousandth_standard_api_list = apis.get('ThousandthStandard')
accumulative_error_standard_api_list = apis.get('AccumulativeErrorStandard')


class TritonStandardRegister(StandardRegistry):
    def __init__(self):
        super().__init__()
        self.api_standard_function_map[CompareConst.ABSOLUTE_THRESHOLD] = absolute_standard_api_list
        self.api_standard_function_map[CompareConst.BINARY_CONSISTENCY] = binary_standard_api_list
        self.api_standard_function_map[CompareConst.ULP_COMPARE] = ulp_standard_api_list
        self.api_standard_function_map[CompareConst.THOUSANDTH_STANDARD] = thousandth_standard_api_list
        self.api_standard_function_map[CompareConst.ACCUMULATIVE_ERROR_COMPARE] = accumulative_error_standard_api_list


def exist_in_precision_standard(kernel_name):
    for api_list in apis.values():
        if kernel_name in api_list:
            return True
    return False
