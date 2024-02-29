import os
from enum import Enum
import numpy as np


def parse_thresh(env_var_name, default_value, min_value):
    env_var = os.environ.get(env_var_name, default=default_value)
    thresh = [value.strip() for value in env_var.split(",")]
    if len(thresh) != 2 or not all(value.isdigit() for value in thresh):
        thresh = default_value.split(",")
    thresh = [max(int(value), min_value) for value in thresh]
    if thresh[0] <= thresh[1]:
        thresh = [int(value) for value in default_value.split(",")]
        
    return thresh


def get_thresh():
    upper_thresh = parse_thresh("NPU_UPPER_THRESH", "1000000,10000", 3)
    sigma_thresh = parse_thresh("NPU_SIGMA_THRESH", "100000,100", 3)
    return upper_thresh, sigma_thresh


class AlarmLevel(Enum):
    LEVEL_1ST = 1
    LEVEL_2ND = 2
    LEVEL_NONE = 3


class IndicatorType(Enum):
    WORD_EMBEDDING = 1
    INPUT_LAYERNORM = 2
    FA = 3
    MLP = 4


class SilentFaultDetectionIndicator:
    MIN_SEV_STEP = 7
    NPU_UPPER_THRESH = []
    NPU_SIGMA_THRESH = []

    def __init__(self,):
        self.max_value = -10 ** 50
        self.min_value = 10 ** 50
        self.prior_value = None

    def __update(self, current_value: float):
        self.max_value = max(self.max_value, current_value)
        self.min_value = min(self.min_value, current_value)
        self.prior_value = current_value
        
    def run(self, current_value: float, step):
        NPU_UPPER_THRESH_1ST = SilentFaultDetectionIndicator.NPU_UPPER_THRESH[0]
        NPU_UPPER_THRESH_2ND = SilentFaultDetectionIndicator.NPU_UPPER_THRESH[1]
        NPU_SIGMA_THRESH_1ST = SilentFaultDetectionIndicator.NPU_SIGMA_THRESH[0]
        NPU_SIGMA_THRESH_2ND = SilentFaultDetectionIndicator.NPU_SIGMA_THRESH[1]

        if current_value in {np.inf} or np.isnan(current_value):
            return AlarmLevel.LEVEL_1ST, None, None
        
        if current_value > NPU_UPPER_THRESH_1ST:
            return AlarmLevel.LEVEL_1ST, None, None
        
        sigma = (self.max_value - self.min_value) / 2
        if sigma > 0 and step >= self.MIN_SEV_STEP:
            delta_value = current_value - self.prior_value
            if delta_value > NPU_SIGMA_THRESH_1ST * sigma:
                return AlarmLevel.LEVEL_1ST, sigma, delta_value
            elif delta_value > NPU_SIGMA_THRESH_2ND * sigma:
                return AlarmLevel.LEVEL_2ND, sigma, delta_value
        if current_value > NPU_UPPER_THRESH_2ND:
            return AlarmLevel.LEVEL_2ND, sigma, delta_value
        self.__update(current_value)
        return AlarmLevel.LEVEL_NONE, None, None


class SilentFaultDetectionAlgorithm:
    def __init__(self):
        self.indicator_dict = dict()
        upper_thresh, sigma_thresh = get_thresh()
        SilentFaultDetectionIndicator.NPU_UPPER_THRESH = upper_thresh
        SilentFaultDetectionIndicator.NPU_SIGMA_THRESH = sigma_thresh

    def run(self, indicator_type: IndicatorType, layer_num: int, current_value: float, step: int):
        indicator_name = f'indicator_type#{indicator_type}#layer#{layer_num}'
        indicator = self.indicator_dict.setdefault(indicator_name, SilentFaultDetectionIndicator())
        result = indicator.run(current_value, step)
        return result
