import pandas as pd

from msprobe.pytorch.api_accuracy_checker.compare.compare_utils import DETAIL_TEST_ROWS
from msprobe.core.common.const import CompareConst
from ..precision_standard.triton_standard_register import absolute_standard_api_list, \
    binary_standard_api_list, ulp_standard_api_list, thousandth_standard_api_list
from .const import accumulative_error_eb_threshold, ulp_err_threshold


def convert_compare_column_to_row(compare_column, api_name):
    compare_column_list = compare_column.to_column_values("pass", " ")
    compare_column_list.insert(0, api_name)
    compare_row = pd.Series(compare_column_list, DETAIL_TEST_ROWS[0])
    return compare_row


def print_check_details(compare_column, api_name):
    if api_name in absolute_standard_api_list:
        standard = CompareConst.ABSOLUTE_THRESHOLD
        metrics = ['inf_nan_error_ratio', 'rel_err_ratio', 'abs_err_ratio']
        values = [compare_column.inf_nan_error_ratio, compare_column.rel_err_ratio, compare_column.abs_err_ratio]
        thresholds = [0, 0, 0]
    elif api_name in binary_standard_api_list:
        standard = CompareConst.BINARY_CONSISTENCY
        metrics = ['error_rate']
        values = [compare_column.error_rate]
        thresholds = [0]
    elif api_name in ulp_standard_api_list:
        standard = CompareConst.ULP_COMPARE
        metrics = ['mean_ulp_error', 'ulp_error_proportion']
        values = [compare_column.mean_ulp_error, compare_column.ulp_error_proportion]
        thresholds = [ulp_err_threshold]
    elif api_name in thousandth_standard_api_list:
        standard = CompareConst.THOUSANDTH_STANDARD
        metrics = ['rel_err_thousandth']
        values = [compare_column.rel_err_thousandth]
        thresholds = [CompareConst.THOUSANDTH_PASS_VALUE]
    else:
        standard = CompareConst.ACCUMULATIVE_ERROR_COMPARE
        metrics = ['inf_nan_error_ratio', 'rel_err_ratio', 'abs_err_ratio', 'eb']
        values = [compare_column.inf_nan_error_ratio, compare_column.rel_err_ratio, compare_column.abs_err_ratio,
                  compare_column.eb]
        thresholds = [0, 0, 0, accumulative_error_eb_threshold]

    print(f"Checked by precision standard:{standard}, metrics:{metrics}, values:{values}, thresholds:{thresholds}")
