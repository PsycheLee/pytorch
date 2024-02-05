import time
from enum import Enum

import numpy as np

OBSERVE_WIN_LEN = 7
SENSITIVITY_COEFF_1 = 1000
SENSITIVITY_COEFF_2 = 1000
SENSITIVITY_COEFF_3 = 1000
SENSITIVITY_COEFF_4 = 1000
SENSITIVITY_THRESH_1 = 100
SENSITIVITY_THRESH_2 = 100
SENSITIVITY_THRESH_3 = 100
SENSITIVITY_THRESH_4 = 100
COEFF_TYPE = 'std'

class IndicatorType(Enum):
    WORD_EMBEDDING = 1
    INPUT_LAYERNORM = 2
    FA =3
    MLP = 4

def std(data):
    data_len = len(data)
    mean = sum(data) / data_len
    squared_diff = 0
    for x in data:
        y = x - mean
        squared_diff += y*y
    stddev = (squared_diff / data_len) ** 0.5
    return stddev

class SilentFaultDetectionIndicator:
    DEFAULT_LAST_ALARM_POSITION = -1000

    def __init__(self, observe_win_len: int = OBSERVE_WIN_LEN):
        self.observe_win_len = observe_win_len
        self.data_list_max_len = self.observe_win_len + 1
        self.data_list = []
        self.last_alarm_position = self.DEFAULT_LAST_ALARM_POSITION

    def __add_data(self, current_value: float):
        self.data_list.append(current_value)
        if len(self.data_list) > self.data_list_max_len:
            self.data_list.pop(0)
    
    def __replace_current_value(self, replace_value: float):
        if self.last_alarm_position + self.data_list_max_len > 0:
            return True
        return False

    def __is_near_last_fault(self):
        if self.last_alarm_position + self.data_list_max_len > 0:
            return True
        return False

    def __detect_silent_fault_outlier(self, sensitivity_coeff, sensitivity_thresh, coeff_type = "mad"):
        if len(self.data_list) < self.data_list_max_len:
            return False
        current_value = self.data_list[-1]
        if current_value > sensitivity_thresh:
            return True
        window = self.data_list[:-1]
        prior_value = window[-1]
        if coeff_type == "mad":
            median = np.median(window)
            coeff = np.median(np.abs(window - median))
        elif coeff_type == "std":
            coeff = std(window)
        else:
            coeff = np.quantile(window, 0.75) - np.quantile(window, 0.25)

        if coeff > 0 and current_value - prior_value > sensitivity_coeff * coeff:
            return True
        return False
    
    def run(self, current_value: float, sensitivity_coeff, sensitivity_thresh, coeff_type = "std"):
        if current_value in {np.inf}:
            return True
        self.__add_data(current_value)
        if len(self.data_list) >= self.data_list_max_len:
            is_fault = self.__detect_silent_fault_outlier(sensitivity_coeff, sensitivity_thresh, coeff_type)
            if is_fault:
                return True
        return False

class SilentFaultDetectionAlgorithm:
    SENSITIVITY_COEFF_MAP = {
        IndicatorType.WORD_EMBEDDING : SENSITIVITY_COEFF_1,
        IndicatorType.INPUT_LAYERNORM : SENSITIVITY_COEFF_2,
        IndicatorType.FA : SENSITIVITY_COEFF_3,
        IndicatorType.MLP : SENSITIVITY_COEFF_4
    }

    SENSITIVITY_THRESH_MAP = {
        IndicatorType.WORD_EMBEDDING : SENSITIVITY_THRESH_1,
        IndicatorType.INPUT_LAYERNORM : SENSITIVITY_THRESH_2,
        IndicatorType.FA : SENSITIVITY_THRESH_3,
        IndicatorType.MLP : SENSITIVITY_THRESH_4
    }

    def __inti__(self, observe_win_len: int = OBSERVE_WIN_LEN):
        self.observe_win_len = observe_win_len
        self.indicator_dict = dict()

    def run(self, indicator_type: IndicatorType, layer_num: int, current_value: float):
        indicator_name = f'indicator_type#{indicator_type}#layer#{layer_num}'
        indicator = self.indicator_dict.setdefault(indicator_name, SilentFaultDetectionIndicator(observe_win_len=OBSERVE_WIN_LEN))
        sensitivity_coeff = self.SENSITIVITY_COEFF_MAP[indicator_type]
        sensitivity_thresh = self.SENSITIVITY_THRESHOLD_MAP[indicator_type]
        result = indicator.run(current_value, sensitivity_coeff, sensitivity_thresh, coeff_type=COEFF_TYPE)
        return result