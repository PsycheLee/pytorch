from enum import Enum

import numpy as np

OBSERVE_WIN_LEN = 7
SENSITIVITY_COEFF_1 = 100000
SENSITIVITY_COEFF_2 = 100000
SENSITIVITY_COEFF_3 = 100000
SENSITIVITY_COEFF_4 = 100000
SENSITIVITY_THRESH_1 = 1000000
SENSITIVITY_THRESH_2 = 1000000
SENSITIVITY_THRESH_3 = 1000000
SENSITIVITY_THRESH_4 = 1000000


class IndicatorType(Enum):
    WORD_EMBEDDING = 1
    INPUT_LAYERNORM = 2
    FA = 3
    MLP = 4


class SilentFaultDetectionIndicator:
    MIN_SEV_STEP = 7

    def __init__(self,):
        self.max_value = -10 ** 50
        self.min_value = 10 ** 50
        self.prior_value = None

    def __update(self, current_value: float):
        self.max_value = max(self.max_value, current_value)
        self.min_value = min(self.min_value, current_value)
        self.prior_value = current_value
    
    def run(self, current_value: float, sensitivity_coeff, sensitivity_thresh, step):
        if current_value in {np.inf}:
            return True
        
        if current_value > sensitivity_thresh:
            return True
        
        coeff = (self.max_value - self.min_value) / 2
        thresh = sensitivity_coeff * coeff
        if coeff > 0 and step >= self.MIN_SEV_STEP and self.prior_value is not None and current_value - self.prior_value > thresh:
            self.__update(current_value)
            return True
        self.__update(current_value)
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

    def __init__(self):
        self.indicator_dict = dict()

    def run(self, indicator_type: IndicatorType, layer_num: int, current_value: float, step: int):
        indicator_name = f'indicator_type#{indicator_type}#layer#{layer_num}'
        indicator = self.indicator_dict.setdefault(indicator_name, SilentFaultDetectionIndicator())
        sensitivity_coeff = self.SENSITIVITY_COEFF_MAP.get(indicator_type)
        sensitivity_thresh = self.SENSITIVITY_THRESH_MAP.get(indicator_type)
        result = indicator.run(current_value, sensitivity_coeff, sensitivity_thresh, step)
        return result
    