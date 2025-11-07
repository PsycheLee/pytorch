import torch_npu

def empty_cache():
    return torch_npu._C._pin_memory_emptyCache()