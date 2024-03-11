import torch
import torch_npu
from torch_npu.asd.asd import silent_fault_detector


def register_asd_hook(x, weight):
    x.register_hook(silent_fault_detector.silent_fault_check_hook(weight))
    return
