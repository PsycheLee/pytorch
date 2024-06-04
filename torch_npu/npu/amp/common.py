import torch_npu


__all__ = ["amp_definitely_not_available"]


def amp_definitely_not_available():
    return not torch_npu.npu.is_available()
