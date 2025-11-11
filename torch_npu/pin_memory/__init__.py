import collections

import torch_npu

def empty_cache():
    return torch_npu._C._pin_memory_emptyCache()


def memory_reserved():
    return memory_stats().get("reserved_bytes.current", 0)


def memory_allocated():
    return memory_stats().get("allocated_bytes.current", 0)


def memory_stats():
    result = []
    def _recurse_add_to_result(prefix, obj):
        if isinstance(obj, dict):
            if len(prefix) > 0:
                prefix += "."
            for k, v in obj.items():
                _recurse_add_to_result(prefix + k, v)
        else:
            result.append((prefix, obj))

    stats = torch_npu._C._pin_memory_stats()
    _recurse_add_to_result("", stats)
    result.sort()
    return collections.OrderedDict(result)